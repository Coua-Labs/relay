# SE-315 distributed GPU training

Annan Khan · 506644 · BESE-15

- [Course report](SE315-Report.pdf) and [editable Markdown source](SE315-Report.md)
- [Seven slides for offline projection](SE315-Slides.pdf)
- [Recorded experiments](evidence/PROVENANCE.json)

Extract the ZIP before opening the PDF so its evidence links can resolve. Open the slide PDF in full-screen mode for the five-minute presentation.

Run this from the extracted folder with Python 3:

```
python Demo.py
```

The heading says **RECORDED EVIDENCE | OFFLINE REPLAY**. The demo reads the bundled JSON and recomputes the comparisons. It needs no network, GPUs, weights, experiment directories or credentials. Look for 1.134x at batch 1,024, 1.078x for cached automatic scheduling, and 327.29 s for the bundled and prefetched fresh-input job.

To rebuild the report after editing the Markdown, run `python build_report.py` with ReportLab and Arial or Liberation Sans installed.
