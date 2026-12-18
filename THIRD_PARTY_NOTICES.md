# Third-Party Licenses

This software includes components from the following third-party projects:

## faster-whisper

This component is licensed under the MIT License:

Copyright (c) 2023, Guillaume Klein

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

## OpenAI Whisper

This component is licensed under the MIT License:

Copyright (c) 2022, OpenAI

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

## Fonts (Syne, Instrument Sans, IBM Plex Mono)

The fonts in `app/static/fonts` are licensed under the SIL Open Font License, Version 1.1.
The full license text and the copyright notices are in `app/static/fonts/OFL.txt`.

- Syne: Copyright 2019 The Syne Project Authors
- Instrument Sans: Copyright 2022 The Instrument Sans Project Authors
- IBM Plex Mono: Copyright 2017 IBM Corp.

## OPUS-MT translation models (Helsinki-NLP)

The translation models the app downloads are the OPUS-MT models of the Language Technology
Research Group at the University of Helsinki (https://huggingface.co/Helsinki-NLP), converted to
CTranslate2 with int8 weights. The translations are the original models' own. Each model keeps
its own license, named in the README of its folder: the `opus-mt-tc-big-*` models are under the
Creative Commons Attribution 4.0 International license (CC-BY-4.0), the other `opus-mt-*` models
under the Apache License 2.0.

Jörg Tiedemann and Santhosh Thottingal. 2020. OPUS-MT: Building open translation services for the
World. Proceedings of the 22nd Annual Conference of the European Association for Machine
Translation (EAMT).
