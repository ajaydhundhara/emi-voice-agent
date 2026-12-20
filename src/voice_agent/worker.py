"""LiveKit Agents dispatch lifecycle with explicitly controlled audio/VAD/ASR pipeline."""

import asyncio
import hashlib
import logging
import os
import time
from contextlib import suppress
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import httpx
from livekit import rtc
from livekit.agents import AgentServer, AutoSubscribe, JobContext, JobRequest, cli, vad
from livekit.plugins import silero
from livekit.rtc.participant import PublishDataError

from .adapters import Gemma, HostedLLM, Qwen
from .borrowers import load_borrowers
from .call import EmiCall
from .config import Settings
from .contracts import PCM
from .endpoint import Endpointer
from .engine import FIXED_LINES, Engine, split_sentences
from .health import dependencies
from .inputs import InputTracks
from .observe import CallRecord, Machine, local_servers, prune, server_info
from .outcome import OUTCOME_PROMPT, save
from .phrases import CachedPhrases
from .prompt import FIXED, SYSTEM_PROMPT, opening
from .pronounce import pronounce
from .speech import HarnessValidator

s = Settings()
BORROWERS = load_borrowers()
PHRASE_CACHE = Path(".cache/tts")
# Bump when TTS sampling or the pronunciation rules change, so cached phrases are re-rendered.
PHRASE_VERSION = "greedy-t0-rp1.1/pronounce-v2"


def fixed_lines() -> list[str]:
    """Lines spoken word for word on every call, as sent to the TTS."""
    lines = [opening(borrower) for borrower in BORROWERS.values()]
    lines += [line for language in FIXED_LINES.values() for line in language]
    lines += [line for fixed in FIXED for line in fixed.values()]
    spoken = [pronounce(sentence) for line in lines for sentence in split_sentences(line)]
    return list(dict.fromkeys(spoken))  # the openings share their first sentence


def phrase_cache(tts: Qwen) -> CachedPhrases:
    voice = Path("voices") / f"{s.qwen_voice}.wav"
    recording = hashlib.sha256(voice.read_bytes()).hexdigest() if voice.is_file() else "none"
    identity = f"{s.qwen_model}|{s.qwen_voice}|{recording}|{PHRASE_VERSION}"
    return CachedPhrases(tts, PHRASE_CACHE, identity)


async def prerender(lines: list[str]):
    """Synthesize fixed lines before the first call so every call plays them instantly."""
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        tts = Qwen(s, client)
        phrases = phrase_cache(tts)
        try:
            for line in lines:
                async for _ in phrases.stream(line):
                    pass
        finally:
            await tts.close()


class LivePlayback:
    def __init__(self):
        self.source = rtc.AudioSource(24000, 1, queue_size_ms=200)
        self.resampler = None
        self.rate = None

    async def write(self, chunk: PCM):
        frame = rtc.AudioFrame(chunk.data, chunk.sample_rate, 1, len(chunk.data) // 2)
        if self.rate != chunk.sample_rate:
            if self.rate is not None:
                raise ValueError("tts_sample_rate_changed")
            self.rate = chunk.sample_rate
            if chunk.sample_rate != 24000:
                self.resampler = rtc.AudioResampler(chunk.sample_rate, 24000, num_channels=1)
        frames = self.resampler.push(frame) if self.resampler else [frame]
        for frame in frames:
            await self.source.capture_frame(frame)

    async def drain(self):
        if self.resampler:
            for frame in self.resampler.flush():
                await self.source.capture_frame(frame)
            self.resampler = None
        self.rate = None
        await self.source.wait_for_playout()

    def clear(self):
        self.source.clear_queue()
        self.resampler = self.rate = None

    async def close(self):
        self.clear()
        await self.source.aclose()


async def accept(request: JobRequest):
    sid, _, borrower_id = request.job.metadata.partition(":")
    # Only accept a dispatch tied to the current server-side reservation.
    if len(sid) != 32 or borrower_id not in BORROWERS or request.job.room.name != "voice-" + sid:
        await request.reject()
        return
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"{s.internal_api_url}/internal/sessions/{sid}",
                headers={"Authorization": "Bearer " + s.internal_secret},
                json={"joined": False},
                timeout=3,
            )
            response.raise_for_status()
        await request.accept(identity="worker-" + sid, name="AI voice assistant")
    except Exception:
        await request.reject()


async def entrypoint(ctx: JobContext):
    import json

    sid, _, borrower_id = ctx.job.metadata.partition(":")
    borrower = BORROWERS[borrower_id]
    stop = asyncio.Event()
    client = httpx.AsyncClient(timeout=15, trust_env=False)
    tts = Qwen(s, client)
    playback = LivePlayback()
    endpoint = Endpointer(s)
    model = silero.VAD.load(sample_rate=16000, max_buffered_speech=1)
    headers = {"Authorization": "Bearer " + s.internal_secret}
    ended = {"reason": None}

    def end(reason: str):
        """Finish the call, keeping the first reason for the call record."""
        if not stop.is_set():
            ended["reason"] = reason
            stop.set()

    record = None
    if s.call_records_dir:
        with suppress(OSError):
            prune(Path(s.call_records_dir), s.call_records_days)
            record = CallRecord.open(Path(s.call_records_dir), sid)
    if record:
        record.write(
            "call_started",
            session=sid,
            borrower_id=borrower.id,
            opening=opening(borrower),
            system_prompt_chars=len(SYSTEM_PROMPT),
            system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:12],
            models={"asr": s.gemma_model, "llm": s.llm_model, "tts": s.qwen_model},
            voice=s.qwen_voice,
            llm_host=urlparse(s.llm_url).netloc,
            vad={k: v for k, v in s.model_dump().items() if k.startswith("vad_")},
            silence_nudge_ms=s.silence_nudge_ms,
            **await server_info(client, s.llm_url),
        )
        servers = await local_servers({"asr": s.gemma_url, "llm": s.llm_url, "tts": s.qwen_url})
        record.start_sampling(Machine({**servers, "worker": os.getpid()}))

    call = EmiCall(borrower, date.today())
    opened = False

    async def emit(event):
        if event["type"] == "transcript":
            call.transcript.append(
                ("caller" if event["role"] == "user" else "agent", event["text"])
            )
        if record:
            record.event(event)
        if ctx.room.isconnected():
            # The caller may hang up between the check and the send.
            with suppress(PublishDataError):
                await ctx.room.local_participant.publish_data(
                    json.dumps(event), reliable=True, topic="voice.event"
                )

    usage = record.usage if record else None
    llm = HostedLLM(s, client, on_usage=usage)
    asr = Gemma(s, client, on_usage=usage)
    # Page every idle model back in while the cached opening plays; a cold local model took
    # 10-20 s on its first request, which stalled or failed the caller's first turn.
    first = [{"role": "assistant", "content": opening(borrower)}]
    warm_task = asyncio.gather(llm.warm(first), asr.warm(), tts.warm(), return_exceptions=True)
    engine = Engine(
        sid,
        asr,
        llm,
        tts,
        HarnessValidator(),
        playback,
        emit,
        pronounce=pronounce,
        phrases=phrase_cache(tts),
        script_lines=tuple(line for fixed in FIXED for line in fixed.values()),
        on_end=end,
        prebuffer_s=s.tts_prebuffer_ms / 1000,
        silence_s=s.silence_nudge_ms / 1000,
        language=borrower.language,
        call=call,
        prepare=llm.warm,
    )
    # Callers often say "hello" as they pick up; it must not start a turn before the opening.
    engine.expect_opening()

    async def capture(track):
        stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1, capacity=50)
        vad_stream = model.stream()

        async def read_vad():
            async for event in vad_stream:
                if event.type != vad.VADEventType.INFERENCE_DONE:
                    continue
                for frame in event.frames:
                    speaking = engine.state == "speaking"
                    for result in endpoint.feed(frame.data.tobytes(), event.probability, speaking):
                        if result.kind == "speech_started":
                            engine.caller_started()
                            await engine.event("listening_state", state="hearing_speech")
                        elif result.kind == "interrupt":
                            await engine.interrupt()
                        elif result.kind == "too_long":
                            await engine.interrupt("utterance_too_long")
                            await engine.event("error", code="utterance_too_long")
                        elif result.kind == "backchannel":
                            await engine.event(
                                "metric", name="backchannel_ms", value=result.speech_ms
                            )
                            await engine.event("listening_state", state="listening")
                            engine.caller_stopped()
                        elif result.kind == "discarded":
                            engine.caller_stopped()
                            await engine.say(engine.lines[engine.language].shorter)
                            await engine.event("listening_state", state="listening")
                        elif result.kind == "utterance":
                            # Audio-time estimate; excludes VAD inference lag, so the
                            # measured end-to-end latency is a slight underestimate.
                            ended_at = time.time() - result.silence_ms / 1000
                            await engine.event(
                                "metric", name="endpointing_ms", value=result.silence_ms
                            )
                            await engine.submit(audio=result.audio, speech_ended_at=ended_at)
                            await engine.event("listening_state", state="listening")

        reader = asyncio.create_task(read_vad())
        try:
            async for event in stream:
                if stop.is_set():
                    break
                if reader.done():
                    await reader
                    break
                vad_stream.push_frame(event.frame)
        except asyncio.CancelledError:
            raise
        except Exception:
            await engine.event("error", code="microphone_stream_failed")
            end("microphone_stream_failed")
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            await vad_stream.aclose()
            await stream.aclose()

    async def lost_input():
        if stop.is_set():
            return  # the call is already over
        engine.pause_silence()
        await engine.interrupt("connection_lost")
        endpoint.reset()

    inputs = InputTracks(capture, lost_input)

    browser = "browser-" + sid

    def browser_microphone(track, publication, participant) -> bool:
        return (
            track.kind == rtc.TrackKind.KIND_AUDIO
            and participant.identity == browser
            and publication.source == rtc.TrackSource.SOURCE_MICROPHONE
        )

    def existing_microphones():
        for participant in ctx.room.remote_participants.values():
            for publication in participant.track_publications.values():
                if publication.track and browser_microphone(
                    publication.track, publication, participant
                ):
                    yield publication.track

    def track_subscribed(track, publication, participant):
        if browser_microphone(track, publication, participant):
            inputs.subscribed(track)

    def track_unsubscribed(track, publication, participant):
        if participant.identity == browser:
            inputs.suspend_soon()

    def participant_disconnected(participant):
        if participant.identity == browser:
            inputs.participant_left()

    def participant_connected(participant):
        if participant.identity == browser:
            inputs.participant_joined()

    ctx.room.on("track_subscribed", track_subscribed)
    ctx.room.on("track_unsubscribed", track_unsubscribed)
    ctx.room.on("participant_disconnected", participant_disconnected)
    ctx.room.on("participant_connected", participant_connected)
    ctx.room.on("reconnecting", lambda: inputs.suspend_soon())
    ctx.room.on(
        "reconnected", lambda: asyncio.create_task(inputs.resume(list(existing_microphones())))
    )
    ctx.room.on("disconnected", lambda *_: end("room_disconnected"))

    async def heartbeat():
        while not stop.is_set():
            if inputs.absent_for() >= 15:
                end("browser_absent")
                return
            try:
                response = await client.post(
                    f"{s.internal_api_url}/internal/sessions/{sid}",
                    headers=headers,
                    json={"joined": inputs.joined},
                    timeout=3,
                )
                if response.status_code == 404:
                    end("session_ended")  # the caller pressed End, or the session expired
                    return
                response.raise_for_status()
            except Exception:
                end("api_heartbeat_failed")
                return
            await asyncio.sleep(2)

    async def report_outcome():
        """Work out the outcome record, save it, and hand it to the API for the page."""
        try:
            reader = HostedLLM(s, client, OUTCOME_PROMPT)
            async with asyncio.timeout(30):
                outcome = await call.outcome(reader.stream)
        except Exception as exc:
            if record:
                record.write("outcome_failed", error=type(exc).__name__)
            return
        if record:
            record.write("outcome", **outcome.model_dump(mode="json"))
        if s.outcomes_file:
            save(outcome, Path(s.outcomes_file))
        with suppress(Exception):
            await client.post(
                f"{s.internal_api_url}/internal/outcomes/{sid}",
                headers=headers,
                json=outcome.model_dump(mode="json"),
                timeout=3,
            )

    heartbeat_task = None
    try:
        await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
        track = rtc.LocalAudioTrack.create_audio_track("assistant", playback.source)
        await ctx.room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )
        heartbeat_task = asyncio.create_task(heartbeat())
        # Subscription can precede callback setup.
        for microphone in existing_microphones():
            inputs.subscribed(microphone)
        async with asyncio.timeout(30):
            await ctx.wait_for_participant(identity=browser)
        await engine.event("listening_state", state="listening")
        opened = True
        await engine.open(opening(borrower))
        await stop.wait()
    except BaseException as exc:
        end(f"worker_{type(exc).__name__}")
        raise
    finally:
        end("worker_exit")
        warm_task.cancel()
        await asyncio.gather(warm_task, return_exceptions=True)
        if heartbeat_task:
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)
        await engine.close()
        await inputs.close()
        await tts.close()
        await playback.close()
        if opened:
            await report_outcome()
        with suppress(Exception):
            await client.post(
                f"{s.internal_api_url}/internal/sessions/{sid}",
                headers=headers,
                json={"ended": True},
                timeout=3,
            )
        if record:
            record.write("server_end", **await server_info(client, s.llm_url))
            await record.close(reason=ended["reason"])
        await client.aclose()
        await ctx.room.disconnect()


def main():
    if s.missing() or s.voice_mode != "live":
        raise SystemExit("Live worker requires valid live configuration; check /health.")
    try:
        asyncio.run(asyncio.wait_for(prerender(fixed_lines()), timeout=600))
    except Exception:
        print("Fixed phrases were not pre-rendered (is the TTS server running?); ", end="")
        print("they will be synthesized and cached on first use.")
    if s.call_records_dir:
        prune(Path(s.call_records_dir), s.call_records_days)
        print(
            f"Call records (transcripts included) go to {s.call_records_dir}/ and are kept "
            f"{s.call_records_days} days; review with: python -m voice_agent.calls"
        )
    os.environ["LIVEKIT_AGENT_NAME"] = "voice-agent"
    # Check that the bundled local Silero model loads before advertising readiness.
    silero.VAD.load(sample_rate=16000, max_buffered_speech=1)
    server = AgentServer(
        ws_url=s.livekit_url,
        api_key=s.livekit_api_key,
        api_secret=s.livekit_api_secret,
        host="127.0.0.1",
        # Production mode otherwise binds its health server to 8081, the local Gemma ASR port.
        port=0,
        num_idle_processes=1,
        log_level="WARN",  # LiveKit accepts WARN, not WARNING
    )
    server.rtc_session(entrypoint, agent_name="voice-agent", on_request=accept)
    health_tasks = set()

    async def readiness():
        async with httpx.AsyncClient(trust_env=False) as client:
            while True:
                states = await dependencies(s, client)
                try:
                    await client.post(
                        s.internal_api_url + "/internal/worker",
                        headers={"Authorization": "Bearer " + s.internal_secret},
                        json={"ready": all(v == "ready" for v in states.values())},
                        timeout=3,
                    )
                except Exception:
                    pass
                await asyncio.sleep(3)

    @server.on("worker_registered")
    def registered(*_):
        if not health_tasks:
            task = asyncio.create_task(readiness())
            health_tasks.add(task)
            task.add_done_callback(health_tasks.discard)

    # Suppress third-party request/exception logging that could contain provider content.
    for name in ("httpx", "httpcore", "livekit", "livekit.agents", "livekit.plugins.silero"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    cli.run_app(server)


if __name__ == "__main__":
    main()
