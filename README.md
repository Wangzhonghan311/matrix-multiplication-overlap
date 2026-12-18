# Matrix multiplication overlap: a border rank bound and local maxima

Zhonghan Wang · [Preprint v1.0.0](Wang_Overlap_v1.0.0.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.25364390)

How accurately can four complex products approximate a matrix multiplication table?
For any rectangular format, the squared Frobenius projection onto a tensor of border rank at most four is at most 96/(9+√39), about 6.29715. For two-by-two multiplication, the bound improves to 6 out of 8. The normalized residual norm is therefore at least 1/2. Section 5 explains why a particular symmetric-power distance test can nevertheless give zero.

A separate example shows how local optimization can stall. For 0.46 ≤ t ≤ 0.465, the identity is locally optimal under complex basis changes on every finite tensor power of the family in Section 6. A fixed change of basis improves the score already at one copy. The allowed neighborhood can depend on t and the power. This example has no rank cap.

The paper leaves the unrestricted 4/3 inequality unresolved. The error is measured on the coefficient tensor.

## Reproduce the checks

Use Python 3.13 in the unpacked archive. Install dependencies once, then run the checks offline.

    python3 -m venv .venv
    . .venv/bin/activate
    python3 -m pip install -r requirements.txt
    python3 verify.py

Run without optimization so assertions are enabled. On macOS, verify the original files with `shasum -a 256 -c SHA256SUMS` before running the checks.

| Paper | Computation in checks/ |
| --- | --- |
| Sections 2–4 | stationary.py tests complex stationarity numerically. squares.py and check.py check the algebra, flattening identities and an omitted-block control. |
| Section 6.1 | joint.py checks all letter pairs exactly and samples the one- and two-copy Hessians numerically. |
| Section 6.2 | blocks.py checks polynomial identities and sign bounds. |
| Section 6.3 | interval.py expands the polynomial in coordinates. dual.py independently evaluates the sign sum at five rational arguments. |

The general proofs are in the paper. To compile the paper run pdfLaTeX twice on src/main.tex from its directory.

## Contributions and licenses

Zhonghan Wang chose the problem, directed the study of fixed-error approximation and the four-term case, and requested repeated verification. OpenAI Codex developed the derivations, performed the calculations, wrote the programs and drafted and revised the text. Google Gemini reviewed an anonymous draft.

The paper, documentation and tables use CC BY 4.0. Code uses Apache 2.0. See [LICENSE](LICENSE) and [Apache-2.0.txt](Apache-2.0.txt).
