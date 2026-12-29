# Deterministic relative approximation of permanents by a regularized determinant bound

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
December 30, 2026 · [Manuscript](main.pdf) · [LaTeX source](main.tex) · [Repository](https://github.com/zxcipo753/deterministic-fptas-structured-permanents-dirac-matchings)

Qian Peng is the corresponding author ([qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)).

## Results

The paper gives deterministic relative approximation algorithms for structured nonnegative permanents and for weighted perfect matchings. Numerical inputs and tolerances are rationals encoded in binary.

| Result | Guarantee |
| --- | --- |
| Theorem 1 | For positive permanent, the bit time is polynomial in the input length, the reciprocal tolerance and the determinant parameter defined below. |
| Theorem 2 | A fully polynomial-time approximation scheme (FPTAS) applies to matrices in $[0,1]^{n\times n}$ with at least $\lceil n/2\rceil-d$ entries at least $\theta$ per row and column for fixed $d\ge 0$ and $0<\theta\le 1$. |
| Theorem 3 | An FPTAS counts weighted perfect matchings in every simple graph of even order $N$ and minimum degree at least $N/2$ with weights in $[\theta,1]$ for fixed $\theta>0$. |
| Theorem 7 | An independent FPTAS handles a fixed number of uniform dense blocks with a balanced bounded-degree interaction. Section 6 gives the size and weight bounds, recognition procedure and extensions. |

The empty permanent is one. A matching test detects zero permanents. For positive permanent and $n\ge 1$, let $P$ be the doubly stochastic scaling after removing all entries unused by positive permutations. The cost parameter is

$$
D(P)=\det\!\left(I-\left(1-\frac{1}{2n}\right)^2 P^tP\right)^{-1}.
$$

Bounded squared Frobenius norm of $P$ suffices for an FPTAS. On a cubic regular zero-one support the parameter can grow exponentially. The unrestricted deterministic FPTAS problem remains open here.

## Reproduction

Run these commands from the directory containing the manuscript. Check the distributed files before recompiling, since a new PDF may carry a different creation time.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -B verify.py
tectonic main.tex
```

The verifier requires only the Python 3 standard library. Its exact checks include the Hermite weights for one through ten nodes, affine Gaussian identities, determinant coefficients, and pruning by prefix. It enumerates 7,343 binary matrices of order four at half degree and 1,858 labelled Dirac graphs of order six. It also checks cut corrections and block balance, including 288 balanced matchings among 1,092 sparse matchings in a three-group example.

Section 7 describes the finite comparisons and their limits. The analytic estimates, lower bounds and complexity arguments are in the manuscript. The program does not implement the full approximation schemes.

## Citation and reuse

Use [CITATION.cff](CITATION.cff) for the authors and release metadata. The work is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
