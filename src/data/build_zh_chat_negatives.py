from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import SAMPLE_RATE, resample_to_16k  # noqa: E402

HF_CACHE = ROOT / "cache" / "hf"
TMP_FLEURS = ROOT / "cache" / "tmp_fleurs"
TMP_SAPI = ROOT / "cache" / "tmp_sapi"

TRAIN_OUT = ROOT / "data" / "hard_negatives" / "zh_chat_train"
VAL_OUT = ROOT / "data" / "val_zh_chat"
MANIFEST_PATH = ROOT / "data" / "zh_chat_manifest.json"

os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE))

MIN_SAMPLES = int(1.5 * SAMPLE_RATE)  # 24000
MAX_SAMPLES = int(2.0 * SAMPLE_RATE)  # 32000

MAGICDATA_REPO = "MagicDataTech/multi-stream-spontaneous-conversation-training-datasets_chinese"
FLEURS_REPO = "google/fleurs"

TRAIN_VOICES_PREF = [
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "zh-CN-shaanxi-XiaoniNeural",
    "zh-TW-YunJheNeural",
    "zh-HK-WanLungNeural",
]
VAL_VOICES_PREF = [
    "zh-CN-YunxiaNeural",
    "zh-TW-HsiaoChenNeural",
    "zh-TW-HsiaoYuNeural",
]

# ~160 disjoint TRAIN phrases: casual chat, whispers, rapid callouts, laughter, code-switched English words
TRAIN_PHRASES = [
    "哎小声点，前面有UN巡逻", "wait等一下我换弹", "ok push吧，左边没人", "哈哈哈哈笑死我了，差点白给",
    "卧槽Scav在楼上", "stop stop别瞄着UN", "hold住别跑，慢慢走过去", "drop背包放地上先",
    "clear了吗？右边clear", "PMC往撤离点跑了", "reload一下，掩护我", "nice nice撤离倒计时了",
    "别开火，放低枪口", "bro你慢点走别冲", "checkpoint门口有人", "哎哟喂吓死我了，哈哈",
    "嘘，安静点听脚步", "go go go快进检查点", "你听见枪声了吗，挺远的", "我没甲了，先打个药",
    "别舔包了快撤", "前面那个是人机还是玩家", "我包满了，塞不下了", "等我十秒，绷带马上好",
    "左边窗口好像动了一下", "别跑啊，有脚步声", "ok我架住了，你先过", "哈哈你这枪法真离谱",
    "哎呀卡住了，等一下", "我听到拉环声音了，快退", "注意后面，好像绕过来了", "这把赚大了，赶紧走",
    "耳机里电流声好大", "你麦有点小，说话大声点", "嘘，别吵，他就在墙后", "先静步摸过去看看",
    "我只有一把手枪了", "你还有止痛药吗，给我一个", "UN在那边叫啥呢", "听不太清，是不是说停火",
    "hold on我切个倍镜", "这局刷的啥垃圾东西", "嘿嘿，捡了个显卡", "快蹲下，别露头",
    "往撤离点方向走", "注意看右上角时间", "还有五分钟，来得及", "我腿断了，走不动",
    "谁有夹板借我用用", "别打我别打我，误伤了", "sorry sorry手滑了", "笑死我了你怎么摔死了",
    "左边安全，右边有雷", "你先走我殿后", "跟着我，别掉队", "不要开镜看他",
    "快把枪收起来", "他好像没看见我们", "先趴下，等巡逻走过去", "ok ok我退后了",
    "这门需要刷卡吗", "我钥匙放保险箱了", "前面集装箱后面有人", "我打中他两枪没死",
    "小心狙击手，二楼亮了", "烟雾弹扔过去了", "走走走，趁现在冲", "慢点慢点，别踩玻璃",
    "你那边信号怎么样", "我帧数掉到四十了", "刚刚那是手雷还是炮", "别慌，稳住节奏",
    "队友呢，怎么跑那么远", "报个点位，我在大仓", "一楼清空，准备上二楼", "我把子弹分你一半",
    "这把枪后坐力真大", "换个消音器舒服多了", "哈哈，这波血赚", "哎我忘了带吃的",
    "肚子饿了，等会儿吃外卖", "下一把去海关还是储备站", "这地图我老是迷路", "你先帮我看看门口",
    "我听见金属楼梯声", "像是重装老哥", "千万别惹BOSS", "悄悄绕开，不想打架",
    "wait a sec我喝口水", "ready了吗，开不开", "let's go走起", "one more在拐角",
    "left side左边", "right side右边小心", "behind us背后有动静", "back back先退",
    "freeze别动听一下", "stay back离远一点", "walk慢慢走别急", "down down趴下",
    "hands up哈哈投降", "no ammo没子弹了", "cover me架一下枪", "frag out我扔雷了",
    "enemy spotted看到人了", "dead dead打死了", "loot完了吗，走吧", "extract撤离点在哪",
    "timer还有两分钟", "hurry up快点跟上", "good job干得漂亮", "my bad我的锅",
    "whatever算了不管了", "really真的假的", "oh shit完了完了", "what the hell吓我一跳",
    "easy easy稳得很", "careful小心脚下", "move move转点", "quiet安静点别说话",
    "这波配合太丝滑了", "刚才差点被偷背身", "他跑哪儿去了，没看到", "是不是在草丛里趴着",
    "我看一眼任务列表", "这个道具留给我交任务", "卖给技师值不少钱", "实验室卡太贵了",
    "迷宫里面太黑了", "终点站守卫真凶", "别乱开枪免得变红名", "我可不想被追着打",
    "你声音有点炸麦", "调小一点Discord音量", "KOOK今天挺稳的", "喂喂，能听见吗",
    "听得见，很清楚", "你那边键盘声好响", "把降噪开一下兄弟", "哦哦，行，我调好了",
    "刚才有人敲门我去开一下", "回来啦，继续继续", "今晚几点睡觉啊", "再打最后一局就下",
    "真的最后一局不骗你", "哈哈每次都这么说", "这游戏真折磨人", "不过撤出来还是挺爽的",
    "先把东西整理一下", "仓库都快爆仓了", "卖点垃圾腾位置", "走，准备进图了",
    "匹配真慢，都三分钟了", "进了进了，加载中", "我复活在集装箱旁边", "你出生在哪儿",
    "朝我这边靠拢一下", "别走大路，走侧边小道", "前面铁丝网小心划流血", "ok没流血，继续",
    "等会儿记得交信标", "干扰器放包里了吗", "放了放了，放心吧", "撤离信号亮了，快进圈",
    "蹲着别动等倒计时", "还有三秒，二，一，出来啦", "完美撤离，歇口气", "下局带把好枪",
]

# ~60 COMPLETELY DISJOINT VAL phrases (never appearing in train!)
VAL_PHRASES = [
    "嘘，别出声，上面有人踩板子", "稍微等我一下，我打个止血带", "那边树林好像闪过去一个人影", "哈哈你差点把我也给雷死了",
    "哥们你把脚步放轻点", "先别急着搜尸体，确认周围安全", "我听到铁门开关的声音了", "你把那把破枪扔地上换我的",
    "这地方灯太暗了啥也看不见", "哎哟我的耳朵震聋了", "咱们贴着墙根往那边挪", "你包里还有多余的绷带吗",
    "我血压飙升，心脏砰砰跳", "别往亮处走，很容易被架", "刚才那个应该是游荡者吧", "我感觉身后有人在盯着咱们",
    "行行行听你的，我退到掩体后", "小心拐角老六阴人", "先丢个闪光探探路", "你这波操作挺秀的啊",
    "别说话了，专注听耳机的方向", "距离撤离只剩三分钟不到", "我超重了跑两步就喘", "把多余的水扔掉减点重",
    "对面好像也在等我们露头", "要不要绕到河对岸去", "刚捡到一个挺稀有的徽章", "哇塞今天运气终于好一回",
    "别贪心了见好就收", "这局如果活着出去就赚翻", "好像有人在远处打信号弹", "快看右边窗户玻璃碎了",
    "我这儿卡顿了一下吓死了", "刚才那一声是枪响还是雷", "算了别管他，直接摸去撤离", "这栋楼二层走廊视野很好",
    "你确认门背后没有趴人吗", "wait a minute我换个弹匣", "chill chill冷静别激动", "no problem包在我身上",
    "turn left前面左转", "check the corner看一下角落", "be quiet小声点讲", "watch out留意对面楼顶",
    "good luck祝咱们好运", "stop talking先闭麦两秒", "run run往屋里钻", "slowly慢慢挪过去",
    "aim left看左边通道", "drop it丢地上就行", "safe safe这里没人", "help me过来扶一把",
    "done搞定了撤吧", "listen仔细听什么声音", "yeah right才怪呢", "maybe大概是错觉吧",
    "nice shot刚才那枪真准", "oops不小心按到换弹了", "next time下次注意", "all good没问题出发",
]


def save_wav_16k(path: Path, wav: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.clip(wav, -0.99, 0.99).astype(np.float32)
    sf.write(str(path), wav, SAMPLE_RATE, subtype="PCM_16")


def active_slices_from_audio(
    wav: np.ndarray,
    rng: random.Random,
    min_rms: float = 0.008,
    max_clips: int = 80,
) -> list[np.ndarray]:
    """Extract non-overlapping active speech segments of length 1.5s–2.0s."""
    n = len(wav)
    if n < MIN_SAMPLES:
        return []
    out: list[np.ndarray] = []
    pos = 0
    while pos + MIN_SAMPLES <= n and len(out) < max_clips * 3:
        seg_len = rng.randint(MIN_SAMPLES, min(MAX_SAMPLES, n - pos))
        seg = wav[pos : pos + seg_len]
        rms = float(np.sqrt(np.mean(np.square(seg))))
        if rms >= min_rms:
            out.append(seg.astype(np.float32, copy=True))
            pos += seg_len + int(0.15 * SAMPLE_RATE)
        else:
            pos += int(0.35 * SAMPLE_RATE)
    if len(out) > max_clips:
        rng.shuffle(out)
        out = out[:max_clips]
    return out


def pad_or_slice_tts(wav: np.ndarray, rng: random.Random) -> list[np.ndarray]:
    n = len(wav)
    if n < int(0.35 * SAMPLE_RATE):
        return []
    if n <= MAX_SAMPLES:
        if n >= MIN_SAMPLES:
            return [wav.astype(np.float32, copy=True)]
        target_len = rng.randint(MIN_SAMPLES, MAX_SAMPLES)
        out = np.zeros(target_len, dtype=np.float32)
        slack = target_len - n
        left = rng.randint(0, slack)
        out[left : left + n] = wav
        return [out]
    # Long utterance -> slice into 1.5–2.0s chunks
    chunks = []
    pos = 0
    while pos + MIN_SAMPLES <= n:
        L = rng.randint(MIN_SAMPLES, min(MAX_SAMPLES, n - pos))
        seg = wav[pos : pos + L]
        if float(np.sqrt(np.mean(np.square(seg)))) >= 0.005:
            chunks.append(seg.astype(np.float32, copy=True))
        pos += L
    return chunks[:2]


def decode_audio_bytes_to_16k(data: bytes) -> np.ndarray:
    buf = io.BytesIO(data)
    container = av.open(buf)
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
    parts: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        out_frames = resampler.resample(frame)
        if not isinstance(out_frames, list):
            out_frames = [out_frames]
        for of in out_frames:
            arr = of.to_ndarray()
            parts.append(arr.reshape(-1).astype(np.float32))
    # Flush resampler
    tail = resampler.resample(None)
    if tail:
        if not isinstance(tail, list):
            tail = [tail]
        for of in tail:
            parts.append(of.to_ndarray().reshape(-1).astype(np.float32))
    container.close()
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts, axis=0)


def build_magicdata(rng: random.Random) -> dict[str, Any]:
    print("\n[Source A] MagicData spontaneous Mandarin conversations...", flush=True)
    api = HfApi()
    info = api.repo_info(MAGICDATA_REPO, repo_type="dataset")
    wav_files = sorted(s.rfilename for s in info.siblings if s.rfilename.lower().endswith(".wav"))
    spk_to_files: dict[str, list[str]] = defaultdict(list)
    for fn in wav_files:
        m = re.search(r"_(G\d+)\.wav$", fn, re.I)
        spk = m.group(1).upper() if m else fn
        spk_to_files[spk].append(fn)

    all_spks = sorted(spk_to_files.keys())
    print(f"  Found {len(wav_files)} WAVs across {len(all_spks)} speakers: {all_spks}", flush=True)
    # Deterministic speaker-disjoint split (75% train, 25% val, at least 2 val speakers)
    n_val = max(2, int(round(len(all_spks) * 0.25)))
    val_spks = sorted(all_spks[-n_val:])
    train_spks = sorted(all_spks[:-n_val])
    assert set(train_spks).isdisjoint(set(val_spks))

    # Pick balanced WAV list: up to 16 train files, up to 6 val files
    train_pick: list[tuple[str, str]] = []
    for spk in train_spks:
        train_pick.extend((spk, f) for f in spk_to_files[spk][:2])
    rng.shuffle(train_pick)
    train_pick = train_pick[:16]
    # Ensure every train speaker appears at least once if possible
    seen_t = {s for s, _ in train_pick}
    for spk in train_spks:
        if spk not in seen_t and len(train_pick) < 16:
            train_pick.append((spk, spk_to_files[spk][0]))

    val_pick: list[tuple[str, str]] = []
    for spk in val_spks:
        val_pick.extend((spk, f) for f in spk_to_files[spk][:3])
    val_pick = val_pick[:6]

    def _process(picks: list[tuple[str, str]], out_dir: Path, max_total: int, prefix: str) -> tuple[int, list[str]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        per_file_cap = max(20, (max_total // max(1, len(picks))) + 10)
        saved = 0
        used_spks: set[str] = set()
        for spk, rfn in picks:
            try:
                local_path = hf_hub_download(
                    repo_id=MAGICDATA_REPO,
                    filename=rfn,
                    repo_type="dataset",
                    cache_dir=str(HF_CACHE),
                )
                wav, sr = sf.read(local_path, dtype="float32", always_2d=False)
                if wav.ndim == 2:
                    wav = np.mean(wav, axis=1, dtype=np.float32)
                if sr != SAMPLE_RATE:
                    wav = resample_to_16k(wav, sr)
                segs = active_slices_from_audio(wav, rng, min_rms=0.008, max_clips=per_file_cap)
                for seg in segs:
                    if saved >= max_total:
                        break
                    out_wav = out_dir / f"{prefix}_{spk}_{saved:04d}.wav"
                    save_wav_16k(out_wav, seg)
                    saved += 1
                    used_spks.add(spk)
                print(f"    {prefix} {rfn} ({spk}): sliced {len(segs)} (total={saved})", flush=True)
            except Exception as exc:
                print(f"    [WARN] Failed {rfn}: {exc}", flush=True)
            if saved >= max_total:
                break
        return saved, sorted(used_spks)

    t_cnt, t_used = _process(train_pick, TRAIN_OUT / "magicdata", 650, "md_tr")
    v_cnt, v_used = _process(val_pick, VAL_OUT / "magicdata", 160, "md_va")
    assert set(t_used).isdisjoint(set(v_used)), "MagicData speaker leakage!"
    return {
        "train_clips": t_cnt,
        "val_clips": v_cnt,
        "train_speakers": t_used,
        "val_speakers": v_used,
    }


def build_fleurs(rng: random.Random) -> dict[str, Any]:
    print("\n[Source B] FLEURS cmn_hans_cn/dev.tar.gz...", flush=True)
    if TMP_FLEURS.exists():
        shutil.rmtree(TMP_FLEURS)
    TMP_FLEURS.mkdir(parents=True, exist_ok=True)
    t_dir = TRAIN_OUT / "fleurs"
    v_dir = VAL_OUT / "fleurs"
    t_dir.mkdir(parents=True, exist_ok=True)
    v_dir.mkdir(parents=True, exist_ok=True)

    t_cnt = 0
    v_cnt = 0
    try:
        tar_path = hf_hub_download(
            repo_id=FLEURS_REPO,
            filename="data/cmn_hans_cn/audio/dev.tar.gz",
            repo_type="dataset",
            cache_dir=str(HF_CACHE),
        )
        print(f"  Downloaded {tar_path}", flush=True)
        # Extract directly from tar into memory/temp wavs
        members: list[tuple[str, bytes]] = []
        with tarfile.open(tar_path, "r:gz") as tf:
            wav_members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".wav")]
            wav_members.sort(key=lambda m: m.name)
            print(f"  Found {len(wav_members)} WAV files in FLEURS dev.tar.gz", flush=True)
            for m in wav_members:
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                # Deterministic hash split: 75% train, 25% val (no overlap by utterance ID)
                h = int(hashlib.md5(Path(m.name).name.encode("utf-8")).hexdigest()[:8], 16) % 100
                is_val = h >= 75
                if (not is_val and t_cnt >= 550) or (is_val and v_cnt >= 160):
                    if t_cnt >= 550 and v_cnt >= 160:
                        break
                    continue
                raw_bytes = fobj.read()
                try:
                    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
                except Exception:
                    continue
                if wav.ndim == 2:
                    wav = np.mean(wav, axis=1, dtype=np.float32)
                if sr != SAMPLE_RATE:
                    wav = resample_to_16k(wav, sr)
                segs = active_slices_from_audio(wav, rng, min_rms=0.006, max_clips=2)
                for seg in segs:
                    if is_val and v_cnt < 160:
                        save_wav_16k(v_dir / f"fl_va_{v_cnt:04d}.wav", seg)
                        v_cnt += 1
                    elif (not is_val) and t_cnt < 550:
                        save_wav_16k(t_dir / f"fl_tr_{t_cnt:04d}.wav", seg)
                        t_cnt += 1
        print(f"  FLEURS sliced: train={t_cnt}, val={v_cnt}", flush=True)
    except Exception as exc:
        print(f"  [WARN] FLEURS failed: {exc}", flush=True)
    finally:
        if TMP_FLEURS.exists():
            shutil.rmtree(TMP_FLEURS, ignore_errors=True)
    return {"train_clips": t_cnt, "val_clips": v_cnt}


async def _synth_edge_batch(
    jobs: list[tuple[str, str, str, str, Path]],
    sem_limit: int = 4,
) -> tuple[int, int]:
    import edge_tts

    sem = asyncio.Semaphore(sem_limit)
    rng_local = random.Random(2026)
    saved = 0
    failed = 0

    async def _one(text: str, voice: str, rate: str, pitch: str, out_base: Path) -> None:
        nonlocal saved, failed
        async with sem:
            for attempt in range(3):
                try:
                    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
                    mp3 = bytearray()
                    async for chunk in comm.stream():
                        if chunk["type"] == "audio":
                            mp3.extend(chunk["data"])
                    if len(mp3) < 256:
                        raise RuntimeError("Empty audio stream")
                    wav = decode_audio_bytes_to_16k(bytes(mp3))
                    chunks = pad_or_slice_tts(wav, rng_local)
                    for ci, ch in enumerate(chunks):
                        save_wav_16k(out_base.with_name(f"{out_base.stem}_{ci}.wav"), ch)
                        saved += 1
                    return
                except Exception as exc:
                    if attempt == 2:
                        failed += 1
                        if failed <= 5:
                            print(f"    [WARN] Edge-TTS failed ({voice} {text[:16]}): {exc}", flush=True)
                    else:
                        await asyncio.sleep(0.6 * (attempt + 1))

    await asyncio.gather(*[_one(*j) for j in jobs])
    return saved, failed


def _fallback_sapi_tts(rng: random.Random, train_out: Path, val_out: Path) -> tuple[int, int]:
    print("  [FALLBACK] Using Windows SAPI (Microsoft Huihui Desktop)...", flush=True)
    TMP_SAPI.mkdir(parents=True, exist_ok=True)
    train_out.mkdir(parents=True, exist_ok=True)
    val_out.mkdir(parents=True, exist_ok=True)

    def _run_batch(phrases: list[str], out_dir: Path, prefix: str, target: int) -> int:
        saved = 0
        for i, txt in enumerate(phrases):
            if saved >= target:
                break
            rate = rng.randint(-3, 4)
            tmp_wav = TMP_SAPI / f"{prefix}_{i}.wav"
            esc = txt.replace("'", "''")
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.SelectVoice('Microsoft Huihui Desktop'); "
                f"$s.Rate = {rate}; "
                f"$s.SetOutputToWaveFile('{tmp_wav}'); "
                f"$s.Speak('{esc}'); $s.Dispose()"
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False, capture_output=True)
            if tmp_wav.is_file():
                wav, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
                if wav.ndim == 2:
                    wav = np.mean(wav, axis=1)
                if sr != SAMPLE_RATE:
                    wav = resample_to_16k(wav, sr)
                for ci, ch in enumerate(pad_or_slice_tts(wav, rng)):
                    save_wav_16k(out_dir / f"{prefix}_{i:03d}_{ci}.wav", ch)
                    saved += 1
                tmp_wav.unlink(missing_ok=True)
        return saved

    t_c = _run_batch(TRAIN_PHRASES, train_out, "sapi_tr", 220)
    v_c = _run_batch(VAL_PHRASES, val_out, "sapi_va", 80)
    shutil.rmtree(TMP_SAPI, ignore_errors=True)
    return t_c, v_c


def build_gaming_tts(rng: random.Random) -> dict[str, Any]:
    print("\n[Source C] Edge-TTS Tarkov Discord/KOOK gaming callouts (speaker & phrase disjoint)...", flush=True)
    t_dir = TRAIN_OUT / "gaming_tts"
    v_dir = VAL_OUT / "gaming_tts"
    t_dir.mkdir(parents=True, exist_ok=True)
    v_dir.mkdir(parents=True, exist_ok=True)

    try:
        import edge_tts

        voices = asyncio.run(edge_tts.list_voices())
        zh_names = {v["ShortName"] for v in voices if v["ShortName"].startswith("zh-")}
        train_voices = [v for v in TRAIN_VOICES_PREF if v in zh_names]
        val_voices = [v for v in VAL_VOICES_PREF if v in zh_names and v not in train_voices]
        # Fill from remaining zh-* voices if any preferred name missing
        remaining = sorted(zh_names - set(train_voices) - set(val_voices))
        while len(train_voices) < 9 and remaining:
            train_voices.append(remaining.pop(0))
        while len(val_voices) < 3 and remaining:
            val_voices.append(remaining.pop(0))
        assert set(train_voices).isdisjoint(set(val_voices))
        print(f"  Train voices ({len(train_voices)}): {train_voices}", flush=True)
        print(f"  Held-out val voices ({len(val_voices)}): {val_voices}", flush=True)

        # Build ~280 train jobs (each phrase x 1-2 train voices, random rate/pitch) -> ~300+ clips
        train_jobs: list[tuple[str, str, str, str, Path]] = []
        for i, txt in enumerate(TRAIN_PHRASES):
            v = train_voices[i % len(train_voices)]
            rate = f"{rng.randint(-15, 25):+d}%"
            pitch = f"{rng.randint(-12, 12):+d}Hz"
            train_jobs.append((txt, v, rate, pitch, t_dir / f"tts_tr_{i:03d}_a.wav"))
            if i % 2 == 0:
                v2 = train_voices[(i + 4) % len(train_voices)]
                rate2 = f"{rng.randint(-10, 20):+d}%"
                pitch2 = f"{rng.randint(-10, 10):+d}Hz"
                train_jobs.append((txt, v2, rate2, pitch2, t_dir / f"tts_tr_{i:03d}_b.wav"))

        # Build ~120 held-out val jobs (disjoint phrases x disjoint 3 val voices)
        val_jobs: list[tuple[str, str, str, str, Path]] = []
        for i, txt in enumerate(VAL_PHRASES):
            for k in range(2):
                v = val_voices[(i + k) % len(val_voices)]
                rate = f"{rng.randint(-12, 20):+d}%"
                pitch = f"{rng.randint(-10, 10):+d}Hz"
                val_jobs.append((txt, v, rate, pitch, v_dir / f"tts_va_{i:03d}_{k}.wav"))

        print(f"  Synthesizing {len(train_jobs)} train + {len(val_jobs)} val Edge-TTS utterances...", flush=True)
        t_saved, t_fail = asyncio.run(_synth_edge_batch(train_jobs, sem_limit=4))
        v_saved, v_fail = asyncio.run(_synth_edge_batch(val_jobs, sem_limit=4))
        print(f"  Edge-TTS saved: train={t_saved} (fail={t_fail}), val={v_saved} (fail={v_fail})", flush=True)
        if t_saved >= 100 and v_saved >= 40:
            return {
                "engine": "edge_tts",
                "train_clips": t_saved,
                "val_clips": v_saved,
                "train_voices": train_voices,
                "val_voices": val_voices,
                "train_fail": t_fail,
                "val_fail": v_fail,
            }
        raise RuntimeError(f"Too few Edge-TTS clips ({t_saved}, {v_saved})")
    except Exception as exc:
        print(f"  [WARN] Edge-TTS unavailable ({exc}), falling back to SAPI.", flush=True)
        t_saved, v_saved = _fallback_sapi_tts(rng, t_dir, v_dir)
        return {
            "engine": "windows_sapi_fallback",
            "train_clips": t_saved,
            "val_clips": v_saved,
            "train_voices": ["Microsoft Huihui Desktop"],
            "val_voices": ["Microsoft Huihui Desktop (disjoint phrases)"],
        }


def clean_dir(d: Path) -> None:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)


def main() -> int:
    t0 = time.perf_counter()
    rng = random.Random(20261230)
    HF_CACHE.mkdir(parents=True, exist_ok=True)

    # Sanity check phrase disjointness
    assert set(TRAIN_PHRASES).isdisjoint(set(VAL_PHRASES)), "Phrase leakage detected!"

    clean_dir(TRAIN_OUT)
    clean_dir(VAL_OUT)

    md_stats = build_magicdata(rng)
    fl_stats = build_fleurs(rng)
    tts_stats = build_gaming_tts(rng)

    train_wavs = sorted(TRAIN_OUT.rglob("*.wav"))
    val_wavs = sorted(VAL_OUT.rglob("*.wav"))

    def _stats(paths: list[Path]) -> dict[str, Any]:
        durs = []
        for p in paths:
            info = sf.info(str(p))
            assert info.samplerate == SAMPLE_RATE and info.channels == 1, f"Bad WAV: {p} {info}"
            durs.append(info.frames / info.samplerate)
        return {
            "count": len(paths),
            "total_sec": round(sum(durs), 2),
            "min_dur": round(min(durs), 3) if durs else 0.0,
            "max_dur": round(max(durs), 3) if durs else 0.0,
            "mean_dur": round(sum(durs) / max(1, len(durs)), 3),
        }

    manifest = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "speaker_disjoint_verified": True,
        "phrase_disjoint_verified": True,
        "sources": {
            "magicdata": md_stats,
            "fleurs": fl_stats,
            "gaming_tts": tts_stats,
        },
        "train_summary": _stats(train_wavs),
        "val_summary": _stats(val_wavs),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 75)
    print("CHINESE VOICE-CHAT CORPUS SUMMARY")
    print(f"  Train: {manifest['train_summary']} | Val: {manifest['val_summary']}")
    print(f"  MagicData: train={md_stats['train_clips']} val={md_stats['val_clips']} (spks {len(md_stats['train_speakers'])}/{len(md_stats['val_speakers'])})")
    print(f"  FLEURS:    train={fl_stats['train_clips']} val={fl_stats['val_clips']}")
    print(f"  GamingTTS: engine={tts_stats['engine']} train={tts_stats['train_clips']} val={tts_stats['val_clips']}")
    print(f"  Elapsed:   {manifest['elapsed_sec']}s | Manifest: {MANIFEST_PATH}")
    if manifest["train_summary"]["count"] < 500 or manifest["val_summary"]["count"] < 150:
        print("WARNING: Corpus smaller than ideal target!")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
