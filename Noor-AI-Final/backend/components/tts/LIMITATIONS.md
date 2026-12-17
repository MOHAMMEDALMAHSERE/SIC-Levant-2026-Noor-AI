# Known limitations (v1.0)
- Speed (test laptop, 13 Dec): GPU GTX 1650 — load 42 s, a 3.5 s sentence in 4.7 s, first streamed audio after 1.1 s. CPU (i5-10500H, 6 cores) — load 36 s, a 3.5 s sentence in 9.3 s (2.7x slower than real time). CPU works but answers are delayed; memory use on an 8 GB machine was not measured.
- Speech quality is not formally evaluated (no MOS). Whisper round-trip on 10 Dec recognised the generated sentences.
- Emotion is conveyed through reference clips (Jordanian dialect, alconost demo dataset); strength of emotion is not measured.
- Long text is split by XTTS; very long answers take proportionally longer. Max 1000 characters per call in the wrapper.
- XTTS can occasionally mispronounce or hallucinate on unusual words/numbers.
