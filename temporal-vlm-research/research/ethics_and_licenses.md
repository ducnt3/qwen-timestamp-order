# Ethics and licenses register

Last verified: 2026-11-15. Sources are listed in `upstream_verification_2026-11-15.md`.

| Asset | License / terms (verified) | Permitted use here | Restrictions we honour |
|---|---|---|---|
| TempCompass annotations and code (GitHub `llyx97/TempCompass`) | CC BY-NC 4.0 ("academic research only") | Non-commercial research evaluation | No commercial use. Cite the paper. The HF mirror card lists no license, so we rely on the upstream repo's terms. |
| TempCompass videos (Shutterstock preview clips, processed by the authors) | **Not addressed by any source we checked.** Third-party rights cannot be granted by the authors' CC BY-NC. | Local caching for evaluation only | **Never commit, host or redistribute** videos or derived frames. **No frames in the paper.** Shutterstock Terms of Use, checked 2026-11-19, forbid displaying unlicensed or watermarked content. |
| Video-MME (if used later) | Academic research only; "cannot distribute, publish, copy, disseminate, or modify … without prior approval" | Evaluation only | Publish IDs and scores only. Only 31 of its short-subset questions are temporal, so it is weak for temporal validation. |
| TVBench (HF `FunAILab/TVBench` @ `1d933b2a`) | Card: CC-BY-4.0; ungated; videos re-hosted from other datasets (Charades/STAR, CLEVRER-like, SSv2 etc.; source licences verified 2026-11-19: CLEVRER CC0, Perception Test CC-BY 4.0, Charades non-commercial academic, MoVQA films not redistributable) | External validation, evaluation only | Videos stay in the local cache; publish IDs and scores only. Action Antonym is excluded because it needs NTU RGB+D access. |
| Vinoground, TemporalBench | Terms forbid modification; TemporalBench is gated (MSR licence, not accepted) | **Not used** as perturbed sets | See `external_validation_candidates_2026-11-15.md`. |
| Qwen3-VL-2B/4B/8B-Instruct | Apache-2.0 (HF model cards, ungated) | Inference, publication of results | Attribution. Revisions are pinned. |
| PaperOrchestra | Apache-2.0; providers are Gemini or OpenAI only | Optional downstream formatting | Its literature agent must not create references. Run it only on approved artifacts. Using it would mean paid API calls, which need approval. |

## Integrity commitments
- **Licensed media stays out of git:** `.gitignore` excludes `*.mp4`, `*.zip`, `data/cache/` and the manifests, since manifests contain benchmark question text.
- **Pilot results are not findings:** they validate the pipeline. Only runs promoted to `results/verified/` may back a claim.
- **No human-subjects data** is involved. No extra annotation is planned yet; hallucination annotation needs its own protocol.

## Open items (owner)
1. ~~Institutional approval for CC BY-NC benchmarks.~~ Not applicable (2026-11-19): personal, non-commercial research by an unaffiliated sole author.
2. ~~Decide whether any video frames may appear in the paper.~~ Decided 2026-11-19 (delegated): only CLEVRER (CC0) and Perception Test (CC-BY 4.0, attributed) frames may appear. Never TempCompass/Shutterstock, MoVQA or Charades. See decision_log.md and plans/reports/researcher-261119-1056-dataset-media-licenses.md. Asking the TempCompass authors is pointless, because they cannot grant Shutterstock rights.
3. Confirm the GPU workstation is personally owned and permitted for this use (spec §15 Q3).
