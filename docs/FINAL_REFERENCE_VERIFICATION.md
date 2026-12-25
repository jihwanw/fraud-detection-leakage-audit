# Final full-list reference verification, R5

Date: 2026-12-25 KST
Reader-facing source: `paper/5th_revision/manuscript/main.tex`
Verification input: `refs_inline_R5.bib`, generated from the inline bibliography without changing its contents.

## Result

**PASS: all 46 cited entries are accounted for; zero undefined citations and zero uncited entries.** The bibliography is ordered by first citation, including citations emitted by generated tables.

## Automated primary-record pass

`ref_verify.py` compared the complete list with Crossref and its primary-record fallbacks. After correcting the author parser, no author-count or author-order discrepancy remained. The tool reports many `FIX` rows solely because the Scientific Reports numbered reference format omits DOI fields that Crossref supplies. The DOI is retained in the author-side verification JSON; omission from the printed entry is a style decision, not an unverified identity.

## Field decisions after reading every non-VERIFIED row

- **Abbasi et al. (2012): corrected.** Crossref DOI `10.2307/41703508` gives *MIS Quarterly* 36(4), 1293–1328. The manuscript had ended the range at 1327; it now ends at 1328.
- **Haunschild (1993), Davis (1991), Bailey et al. (2014): retained.** The current Crossref records expose only the first page. The complete ranges in the manuscript were checked in the prior publisher/issue-level audit and are not replaced by incomplete registry values.
- **Mizruchi (1996): retained without an issue number.** *Annual Review of Sociology* volume 22 is a volume-level annual publication; the printed entry’s 271–298 range is retained.
- **Hagberg et al. (2008): retained.** The reader-facing proceedings title identifies the 7th Python in Science Conference and the 11–15 page range; the registry’s shortened venue title does not justify replacing the proceedings title.
- **Kaufman et al. (2012): verified directly.** DOI `10.1145/2382577.2382579`, *ACM Transactions on Knowledge Discovery from Data* 6(4), 1–21, matches the manuscript. The automated tool found only a secondary title search in this run, so the earlier direct DOI verification controls.

## Items outside Crossref

The following were checked against their primary official records rather than filled from secondary indexes:

- Burt, *Structural Holes* (Harvard University Press book record).
- PCAOB AS 2401 and IAASB ISA 240 (official auditing standards).
- Audit Analytics feed 39 and the provider’s 2013 category description (licensed dataset/source documentation and provider page).
- Lemaître et al. (2017), JMLR 18(17), 1–5 (official JMLR record).
- SEC Form 10-K General Instruction A(2) and SEC Financial Statement Data Sets (official SEC documents).
The institutional-source claims still retained in the manuscript are separately recorded in `INSTITUTIONAL_FACTS_SREP_R5.json`; the strict institutional-fact audit passes. The verified SEC proposal, withdrawal notice and EU AI Act entries were removed from the reader-facing bibliography after the final prose review deleted the corresponding policy detour; their verification records remain in the author-side archive.

## Citation-list integrity

- Bibliography entries: 46.
- Unique cited keys: 46.
- Undefined keys: 0.
- Uncited entries: 0.
- First-citation order equals bibliography order: PASS.
- Reference changes in the final prose pass: the verified Abbasi page-range correction is retained. Healy and Palepu (2003), McCrum (2022), ACFE (2024), Heemskerk and Takes (2016), SEC (2023), SEC (2025), and Regulation (EU) 2024/1689 were removed only after the corresponding prose was deleted; no bibliography-only entry remains.

Machine-readable evidence and the unedited automatic report remain in this folder. `refs_proposed.bib` is not applied because its DOI additions and incomplete-page proposals do not match the reader-facing reference style and the field decisions above.
