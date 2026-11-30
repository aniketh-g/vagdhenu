"""Reusable render core for Vāgdhenu — the gold per-hemistich pipeline as a callable.

This is a faithful extraction of render.py's render_clip(): the helper functions are copied
verbatim and the model-load + per-piece synthesis live in a `Renderer` class whose `render_one()`
RETURNS audio (sr, np.float32) instead of writing a wav. render.py remains the frozen batch path;
this module exists so the Gradio demo (and any interactive caller) can load the models once and
render single inputs without argparse / file I/O.

Usage:
    r = Renderer(voice_path, voc_path, bank_path, device="cuda")
    sr, audio = r.render_one("तस्मै नमः ...", meter="anuṣṭubh")
"""
import os, sys, glob, json, re, numpy as np, torch
from contextlib import contextmanager, nullcontext

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep_text as PT  # noqa: E402

SR = 24000
# Unknown/unmatched vṛtta -> render against this meter's reference rather than erroring. An
# unrecognized verse is almost always a real metered vṛtta we failed to classify, so a flowing
# 14-syllable triṣṭubh-class reference generalizes better than crashing (or the flat gadya prose
# template). Resolves via the wav-stem alias in the bank LUT.
FALLBACK_METER = "vasantatilaka"

# Text helpers live in chant_text.py (shared with the MLX backend); re-exported here.
from chant_text import (  # noqa: E402,F401
    n_aksharas, _aksharas, _rep_depths, _danda_fix, _anusvara_m, _satva, _visarga_ksha,
    _hna_metathesis, _vocalic_l, gate, _ends_halant, split_padas, detect_meter_key,
    _VMATRA, _VECHO_SHORT, _VLONG, _AN_KA, _AN_CA, _AN_TTA, _AN_TA, _SATVA, _KSHA, _VIRAMA, _DANDAS,
)


class Renderer:
    """Loads DiT + vocos + BigVGAN + the reference bank ONCE; render_one() synthesizes a single input."""

    def __init__(self, voice_path, voc_path, bank_path, device="cuda", vocab_file=None,
                 speed=0.90, nfe=64, cfg=3.0, gap=0.55, gap_halant=0.20):
        import bigvgan
        from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text
        from f5_tts.model import DiT
        self.device = device
        self.speed = speed; self.nfe = nfe; self.cfg = cfg
        self.gap = gap; self.gap_halant = gap_halant
        self._preprocess = preprocess_ref_audio_text
        import torchaudio as ta
        self._ta = ta

        CFG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
        # vocab.txt (IndicF5's MIT tokenizer vocab) ships beside the bank; fall back to the IndicF5
        # cache for legacy local setups. Never index an empty glob.
        _cands = [vocab_file, os.path.join(os.path.dirname(bank_path), "vocab.txt")] \
            + glob.glob(os.path.expanduser(
                "~/.cache/huggingface/hub/models--ai4bharat--IndicF5/snapshots/*/checkpoints/vocab.txt"))
        vocab = next((v for v in _cands if v and os.path.exists(v)), None)
        if vocab is None:
            raise FileNotFoundError("vocab.txt not found (pass vocab_file= or ship it beside bank.json)")
        self.cfm = load_model(DiT, CFG, mel_spec_type="vocos", vocab_file=vocab, device=device)
        ck = torch.load(voice_path, map_location="cpu", weights_only=True)
        ema = {k.replace("ema_model.", ""): v for k, v in ck["ema_model_state_dict"].items()
               if k not in ("initted", "step")}
        self.cfm.load_state_dict(ema, strict=False); self.cfm.eval()

        real_voc = load_vocoder("vocos")
        class Cap:
            def __init__(s, r): s.r = r; s.last = None
            def decode(s, m): s.last = m.detach().cpu().numpy(); return s.r.decode(m)
        self.cap = Cap(real_voc)

        g = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_24khz_100band_256x", use_cuda_kernel=False)
        bsd = torch.load(voc_path, map_location="cpu"); bsd = bsd.get("model", bsd)
        g.load_state_dict(bsd); g.remove_weight_norm(); g = g.to(device).eval()
        for p in g.parameters(): p.requires_grad = False
        self.g = g

        self._bank = json.load(open(bank_path, encoding="utf-8"))
        self._bdir = os.path.dirname(bank_path)
        self._lut = {}
        for _k, _v in self._bank.items():
            if _k.startswith("_") or not isinstance(_v, dict) or "wav" not in _v: continue
            self._lut[_k.lower()] = _v
            self._lut[_v["wav"].replace(".wav", "").lower()] = _v
        self._primes = self._bank.get("repeat_primes", {})
        self._refcache = {}

    def meters(self):
        return [k for k, v in self._bank.items()
                if not k.startswith("_") and isinstance(v, dict) and "wav" in v]

    def _bvgan(self, mel):
        m = torch.from_numpy(mel).to(self.device)
        with torch.no_grad():
            if m.dim() == 3 and m.shape[1] != 100 and m.shape[2] == 100: m = m.transpose(1, 2)
            return self.g(m).squeeze().cpu().numpy().astype(np.float32)

    def _get_ref(self, meter):
        key = meter.lower().replace(".wav", "")
        if key in self._refcache: return self._refcache[key]
        if key not in self._lut:
            if FALLBACK_METER not in self._lut:
                raise ValueError(f"meter '{meter}' not in bank (and fallback '{FALLBACK_METER}' missing)")
            print(f"[meter] unknown vṛtta '{meter}' -> fallback '{FALLBACK_METER}'", flush=True)
            key = FALLBACK_METER
            if key in self._refcache:
                self._refcache[meter.lower().replace('.wav', '')] = self._refcache[key]
                return self._refcache[key]
        e = self._lut[key]
        ref_wav = os.path.join(self._bdir, e["wav"]); ref_text = e["ref_text"]
        sps = float(e.get("sec_per_syll", 0.26))
        ref_audio, ref_t = self._preprocess(ref_wav, ref_text, clip_short=True)
        ra, sr = self._ta.load(ref_audio); ref_len = ra.shape[-1] / sr
        val = (ref_audio, ref_t, sps, ref_len, ref_text)
        self._refcache[key] = val
        return val

    def _stitch(self, segs, GAPS, fric=False, halant=False):
        if len(segs) == 1: return gate(segs[0], fric=fric, halant=halant)
        b = []; last = len(segs) - 1
        for i, s in enumerate(segs):
            b += [gate(s, fric=(fric and i == 0), halant=(halant and i == last)),
                  GAPS[i] if i < len(GAPS) else GAPS[-1]]
        return np.concatenate(b[:-1])

    def _pingala_frontend(self):
        if not hasattr(self, "_pingala_encoder"):
            pingala_inference = os.path.join(os.path.dirname(os.path.dirname(HERE)), "inference")
            if pingala_inference not in sys.path:
                sys.path.insert(0, pingala_inference)
            from text_encoding import PingalaTextFrontend
            parameter = next(self.cfm.transformer.parameters())
            self._pingala_encoder = PingalaTextFrontend(
                device=parameter.device, dtype=parameter.dtype,
            )
        return self._pingala_encoder

    def _teacher_frontend(self):
        if not hasattr(self, "_teacher_encoder"):
            pingala_inference = os.path.join(os.path.dirname(os.path.dirname(HERE)), "inference")
            if pingala_inference not in sys.path:
                sys.path.insert(0, pingala_inference)
            from text_encoding import TeacherCentroidFrontend
            parameter = next(self.cfm.transformer.parameters())
            self._teacher_encoder = TeacherCentroidFrontend(
                device=parameter.device, dtype=parameter.dtype,
            )
        return self._teacher_encoder

    def _pingala_text_info(self, raw_ref_text, raw_gen_text):
        frontend = self._pingala_frontend()
        full_text = raw_ref_text + " " + raw_gen_text
        ref_count = frontend.phoneme_count(raw_ref_text)
        total_count = frontend.phoneme_count(full_text)
        return full_text, ref_count, total_count - ref_count

    @contextmanager
    def _use_contextual_pingala(self, raw_text, phoneme_count):
        text_module = self.cfm.transformer.text_embed
        original_forward = text_module.forward
        original_sample = self.cfm.sample

        frontend = self._pingala_frontend()

        old_text_ids = None
        dumped = False

        def sample_with_pingala_length(*args, **kwargs):
            nonlocal old_text_ids

            original_text = kwargs["text"]

            if torch.is_tensor(original_text):
                old_text_ids = original_text.detach().clone().to(self.device)
            else:
                from f5_tts.model.utils import list_str_to_idx
                old_text_ids = list_str_to_idx(
                    original_text,
                    self.cfm.vocab_char_map,
                ).to(self.device)

            kwargs["text"] = torch.zeros(
                (1, phoneme_count),
                dtype=torch.long,
                device=self.device,
            )

            return original_sample(*args, **kwargs)

        def stats(name, a, b):
            if a.shape[1] == 0:
                return

            mse = torch.nn.functional.mse_loss(
                a.float(),
                b.float(),
            ).item()

            cos = torch.nn.functional.cosine_similarity(
                a.float(),
                b.float(),
                dim=-1,
            ).mean().item()

            print(
                f"[conditioning] {name}: "
                f"MSE={mse:.6f} cosine={cos:.6f}",
                flush=True,
            )

        def pingala_forward(text, seq_len, drop_text=False):
            nonlocal dumped

            if drop_text:
                return original_forward(
                    text,
                    seq_len,
                    drop_text=True,
                )

            _, pingala = frontend.encode(
                raw_text,
                seq_len=seq_len,
            )

            pingala = pingala.unsqueeze(0).to(
                device=text.device,
                dtype=text_module.text_embed.weight.dtype,
            )

            # Exact old Vāgdhenu conditioning for the same text and seq_len.
            old = original_forward(
                old_text_ids,
                seq_len,
                drop_text=False,
            )

            if not dumped:
                dumped = True

                old_count = old_text_ids.shape[1]
                pingala_count = phoneme_count

                common = min(
                    old_count,
                    pingala_count,
                )

                filler_start = max(
                    old_count,
                    pingala_count,
                )

                print(
                    "\n[conditioning comparison]"
                    f"\nseq_len={seq_len}"
                    f"\nold tokens={old_count}"
                    f"\nPingala phonemes={pingala_count}",
                    flush=True,
                )

                # Whole tensor
                stats(
                    "WHOLE",
                    old,
                    pingala,
                )

                # Positions where both sides contain text tokens.
                stats(
                    "TEXT/PREFIX",
                    old[:, :common],
                    pingala[:, :common],
                )

                # Positions where both sides are definitely filler.
                stats(
                    "SHARED FILLER",
                    old[:, filler_start:],
                    pingala[:, filler_start:],
                )

                # If token counts differ, this region is text on one side
                # and filler on the other.
                if old_count != pingala_count:
                    stats(
                        "BOUNDARY MISMATCH",
                        old[:, common:filler_start],
                        pingala[:, common:filler_start],
                    )

                root = os.path.dirname(
                    os.path.dirname(HERE)
                )

                dump_dir = os.path.join(
                    root,
                    "data",
                    "conditioning_debug",
                )
                os.makedirs(
                    dump_dir,
                    exist_ok=True,
                )

                dump_path = os.path.join(
                    dump_dir,
                    "conditioning.pt",
                )

                torch.save(
                    {
                        "old": old.detach().cpu(),
                        "pingala": pingala.detach().cpu(),
                        "seq_len": seq_len,
                        "old_token_count": old_count,
                        "pingala_phoneme_count": pingala_count,
                        "text": raw_text,
                    },
                    dump_path,
                )

                print(
                    f"dumped: {dump_path}\n",
                    flush=True,
                )

            return pingala

        self.cfm.sample = sample_with_pingala_length
        text_module.forward = pingala_forward

        try:
            yield
        finally:
            self.cfm.sample = original_sample
            text_module.forward = original_forward

    def _pingala_embeddings(self, raw_ref_text, raw_gen_text, source=None):
        frontend = self._pingala_frontend()

        # Only determine where the reference ends.
        ref_varNas, _ = frontend.encode(raw_ref_text)

        # IMPORTANT:
        # Contextualize reference + generated text in ONE sequence,
        # so positions do not restart and the contextual blocks can
        # see across the reference/generated boundary.
        all_varNas, all_embeddings = frontend.encode(
            raw_ref_text + " " + raw_gen_text
        )

        ref_count = len(ref_varNas)
        gen_count = len(all_varNas) - ref_count

        return all_embeddings, ref_count, gen_count

    @staticmethod
    def _old_token_counts(ref_text, gen_text, ref_len):
        from f5_tts.infer.utils_infer import chunk_text, convert_char_to_pinyin
        max_chars = int(len(ref_text.encode("utf-8")) / ref_len * (25 - ref_len))
        chunks = chunk_text(gen_text, max_chars=max_chars)
        if len(chunks) != 1:
            raise ValueError("Text frontend comparison requires one F5 text chunk per piece")
        ref_for_model = ref_text + (" " if len(ref_text[-1].encode("utf-8")) == 1 else "")
        old_ref_tokens = convert_char_to_pinyin([ref_for_model])[0]
        old_tokens = convert_char_to_pinyin([ref_for_model + chunks[0]])[0]
        if old_tokens[:len(old_ref_tokens)] != old_ref_tokens:
            raise ValueError("F5 tokenization changed the reference prefix at the boundary")
        return len(old_tokens), len(old_ref_tokens)

    @contextmanager
    def _use_pingala_embeddings(self, embeddings, reference_token_count=0):
        """Inject phoneme vectors after F5's text stack; retain its CFG null path."""
        text_module = self.cfm.transformer.text_embed
        original_forward = text_module.forward
        original_sample = self.cfm.sample
        text_count = reference_token_count + embeddings.shape[0]
        old_text_ids = None
        sample_calls = 0

        def sample_with_phoneme_length(*args, **kwargs):
            nonlocal old_text_ids, sample_calls
            sample_calls += 1
            if sample_calls != 1 or args or "text" not in kwargs:
                raise RuntimeError("Feature frontend expected one keyword-based CFM.sample call")
            if reference_token_count:
                from f5_tts.model.utils import list_str_to_idx
                old_text_ids = list_str_to_idx(kwargs["text"], self.cfm.vocab_char_map).to(self.device)
            kwargs["text"] = torch.zeros((1, text_count), dtype=torch.long, device=self.device)
            return original_sample(**kwargs)

        def feature_text_forward(text, seq_len, drop_text=False):
            if drop_text:
                return original_forward(text, seq_len, drop_text=True)
            if text_count > seq_len:
                raise ValueError(f"{text_count} text positions exceed {seq_len} mel frames")
            # F5's null text supplies only the required post-text padding.
            result = original_forward(text, seq_len, drop_text=True).clone()
            if reference_token_count:
                old_context = original_forward(old_text_ids, seq_len, drop_text=False)
                result[:, :reference_token_count] = old_context[:, :reference_token_count]
            result[:, reference_token_count:text_count] = embeddings.to(result).unsqueeze(0)
            return result

        self.cfm.sample = sample_with_phoneme_length
        text_module.forward = feature_text_forward
        try:
            yield
        finally:
            self.cfm.sample = original_sample
            text_module.forward = original_forward

    @contextmanager
    def _capture_text_shape(self, shapes, tensors=None):
        def record_shape(_module, _inputs, output):
            if not shapes:
                shapes.append(tuple(output.shape))
                if tensors is not None:
                    tensors.append(output.detach().clone())
        handle = self.cfm.transformer.text_embed.register_forward_hook(record_shape)
        try:
            yield
        finally:
            handle.remove()

    @contextmanager
    def _replay_text_stack(self, captured):
        """Return the exact normal post-text-stack tensor on the conditional pass."""
        text_module = self.cfm.transformer.text_embed
        original_forward = text_module.forward

        def replay_forward(text, seq_len, drop_text=False):
            if drop_text:
                return original_forward(text, seq_len, drop_text=True)
            expected = (text.shape[0], seq_len, text_module.text_embed.embedding_dim)
            if tuple(captured.shape) != expected:
                raise ValueError(f"Captured text shape {tuple(captured.shape)} != {expected}")
            return captured

        text_module.forward = replay_forward
        try:
            yield
        finally:
            text_module.forward = original_forward

    def render_one(self, text, meter, seed=60, no_sandhi=True, speed=None, sps=None,
                   text_frontend="normal", report_text=False, capture_text=False,
                   captured_text=None):
        """Synthesize one shloka. text = free Devanagari (split into padas on newline/danda).
        Returns (sr, audio float32). Pipeline is identical to render.py's render_clip()."""
        if text_frontend not in ("normal", "hybrid", "pingala", "teacher", "replay"):
            raise ValueError(f"Unknown text frontend: {text_frontend}")
        padas = text if isinstance(text, list) else split_padas(text)
        if not padas: raise ValueError("empty text")
        if text_frontend == "replay" and (captured_text is None or len(captured_text) != len(padas)):
            raise ValueError("Replay needs one captured text tensor per generated piece")
        ref_audio, ref_t, ref_sps, ref_len, raw_ref_text = self._get_ref(meter)
        if sps is not None: ref_sps = float(sps)
        spd = float(speed) if speed is not None else self.speed

        def _basetext(p):
            return PT.model_text_sandhi(p, echo_final=False) if not no_sandhi else PT.model_text(p)
        PIECES = [_basetext(p) for p in padas]
        if not no_sandhi:
            PIECES = [_satva(x) for x in PIECES]
        PIECES = [_danda_fix(_visarga_ksha(_anusvara_m(x))) for x in PIECES]
        PIECES = [_hna_metathesis(x) for x in PIECES]
        PIECES = [_vocalic_l(x) for x in PIECES]

        _ra, _rt, _raw_ref_text = ref_audio, ref_t, raw_ref_text
        _mono = max((_rep_depths(_aksharas(x))[0] for x in PIECES), default=1)
        _di   = max((_rep_depths(_aksharas(x))[1] for x in PIECES), default=1)
        _pick = None
        if _di >= 3:
            _pick = next((k for k in ["prime_jaya", "prime_chata"]
                          if k in self._primes and self._primes[k].get("di_max", 0) >= _di), None) \
                    or next((k for k, v in self._primes.items()
                             if isinstance(v, dict) and v.get("di_max", 0) >= _di), None)
        if _pick is None and _mono >= 2 and "prime_mono" in self._primes \
                and self._primes["prime_mono"].get("mono_max", 0) >= _mono:
            _pick = "prime_mono"
        if _pick:
            _pv = self._primes[_pick]
            _raw_ref_text = _pv["ref_text"]
            _ra, _rt = self._preprocess(os.path.join(self._bdir, _pv["wav"]), _raw_ref_text, clip_short=True)
            _prb, _psr = self._ta.load(_ra); ref_len = _prb.shape[-1] / _psr

        NSYLL = [n_aksharas(x) for x in PIECES]
        GAPS = [np.zeros(int(self.gap*SR) + (int(self.gap_halant*SR) if _ends_halant(_p) else 0),
                         dtype=np.float32) for _p in PIECES]
        from f5_tts.infer.utils_infer import infer_process
        self.last_text_diagnostics = []
        self.last_text_conditioning = []
        bseg = []
        for i, p in enumerate(PIECES):
            pingala_text = None
            total_phonemes = None
            embeddings = None
            ref_phonemes = 0
            gen_phonemes = 0
            old_tokens = 0
            old_ref_tokens = 0

            if text_frontend == "pingala":
                pingala_text, ref_phonemes, gen_phonemes = self._pingala_text_info(
                    _raw_ref_text, padas[i],
                )
                total_phonemes = ref_phonemes + gen_phonemes
                if report_text:
                    old_tokens, old_ref_tokens = self._old_token_counts(_rt, p, ref_len)
            elif text_frontend in ("hybrid", "teacher"):
                embeddings, ref_phonemes, gen_phonemes = self._pingala_embeddings(
                    _raw_ref_text, padas[i], source=text_frontend,
                )
                old_tokens, old_ref_tokens = self._old_token_counts(_rt, p, ref_len)
            elif report_text:
                old_tokens, old_ref_tokens = self._old_token_counts(_rt, p, ref_len)

            selected_embeddings, reference_tokens = (None, 0)
            if text_frontend == "teacher":
                selected_embeddings = embeddings
            elif text_frontend == "hybrid":
                selected_embeddings, reference_tokens = embeddings[ref_phonemes:], old_ref_tokens

            conditioning_shapes = []
            captured_outputs = []
            au = None
            for att in range(4):
                torch.manual_seed(seed + att)
                _fixd = ref_len + NSYLL[i] * ref_sps if (ref_sps > 0 and NSYLL) else None
                if text_frontend == "pingala":
                    conditioning = self._use_contextual_pingala(pingala_text, total_phonemes)
                elif text_frontend == "replay":
                    conditioning = self._replay_text_stack(captured_text[i])
                elif text_frontend in ("hybrid", "teacher"):
                    conditioning = self._use_pingala_embeddings(selected_embeddings, reference_tokens)
                else:
                    conditioning = nullcontext()
                shape_capture = (
                    self._capture_text_shape(conditioning_shapes, captured_outputs if capture_text else None)
                    if report_text or capture_text else nullcontext()
                )
                with conditioning, shape_capture:
                    w, sr, _ = infer_process(
                        _ra, _rt, p, self.cfm, self.cap, mel_spec_type="vocos",
                        speed=spd, nfe_step=self.nfe, cfg_strength=self.cfg,
                        device=self.device, fix_duration=_fixd,
                    )
                w = np.array(w, dtype=np.float32)
                if np.abs(w).max() > 1.5:
                    w = w / 32768.0
                if float(np.sqrt((w ** 2).mean())) > 0.04:
                    au = w
                    break
            if au is None:
                au = w
            y = self._bvgan(self.cap.last)
            mx = np.abs(y).max()
            if mx > 1:
                y = y / mx * 0.97
            bseg.append(y)
            if capture_text:
                self.last_text_conditioning.append(captured_outputs[0])
            if report_text:
                info = dict(
                    old_tokens=old_tokens,
                    pingala_phonemes=ref_phonemes + gen_phonemes,
                    old_boundary=old_ref_tokens,
                    pingala_boundary=ref_phonemes,
                    conditioning_shape=conditioning_shapes[0] if conditioning_shapes else None,
                )
                self.last_text_diagnostics.append(info)
                print(
                    f"[{text_frontend}] old tokens={old_tokens}; Pingala phonemes={info['pingala_phonemes']}; "
                    f"reference/generated boundary indices: old={old_ref_tokens}, Pingala={ref_phonemes}; "
                    f"final text-conditioning shape={info['conditioning_shape']}", flush=True,
                )

        _slp = PT.align_slp1(padas[0])
        fric = bool(_slp) and _slp[0] in ("S", "z", "s", "h")
        halant = _ends_halant(PIECES[-1])
        final = self._stitch(bseg, GAPS, fric=fric, halant=halant)
        return SR, final
