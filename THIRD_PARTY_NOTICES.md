# Source acknowledgments

The shared routines build on Liping Bai's MIT-licensed Python implementations
in [BP_Filters](https://github.com/BaiLiping/BP_Filters/tree/b2ac04c9e85f0511e16f58bac3d918cd6a4910de)
and [RFS_Filters](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b).
Their copyright notice is in [LICENSE](LICENSE).

The point-target sum-product updates follow the equations used in
[Meyer et al.](https://doi.org/10.1109/JPROC.2018.2789427) and the Python
implementation in [BP_Filters](https://github.com/BaiLiping/BP_Filters/blob/b2ac04c9e85f0511e16f58bac3d918cd6a4910de/THIRD_PARTY_NOTICES.md).
The coordinated turn model derives from the kinematics used by the same
project's extended object tracker.

## Score Kalman filter

The score-matching and Stein equations follow Kaito Iwasaki, Anthony Bloch,
Taeyoung Lee and Maani Ghaffari, [The Score Kalman Filter](https://arxiv.org/abs/2605.16644v2).
The implementation and numerical checks draw on the authors'
[Python companion](https://arxiv.org/src/2605.16644v2/anc/score-kalman-filter-companion.zip),
particularly `skf/numerics.py`. The archive carries the following notice.

```text
MIT License

Copyright (c) 2026 Anonymous (NeurIPS 2026 submission)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MATLAB tracking reference

The original RFS Filters project credited Ángel F. García-Fernández's
[MTT](https://github.com/Agarciafernandez/MTT) for its MATLAB-to-Python
translation. We retain the [upstream notice](https://github.com/Agarciafernandez/MTT/blob/master/license.txt)
here to acknowledge that lineage.

```text
Copyright (c) 2019, Angel F. Garcia-Fernandez
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
