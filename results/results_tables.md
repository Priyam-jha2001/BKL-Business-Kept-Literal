## Locked MailEx test set (375 emails)

| Model | Asks F1 | Owner acc. | Due EM | Meetings F1 | Shared F1 | People F1 | needs_reply acc. | Invented-ask rate | Valid JSON | s / email |
|---|---|---|---|---|---|---|---|---|---|---|
| Base 0-shot | 0.078 | 0.143 | 0.286 | 0.103 | 0.102 | 0.244 | 0.603 | 0.112 | 0.997 | 0.626 |
| Base 3-shot | 0.062 | 0.444 | 0.889 | 0.226 | 0.007 | 0.247 | 0.515 | 0.051 | 0.835 | 0.778 |
| Tuned N=1,000 (3 seeds) | 0.601 +/- 0.005 | 0.628 +/- 0.024 | 0.961 +/- 0.006 | 0.215 +/- 0.042 | 0.494 +/- 0.013 | 0.173 +/- 0.032 | 0.875 +/- 0.006 | 0.174 +/- 0.028 | 0.996 +/- 0.001 | 1.223 +/- 0.055 |
| Tuned N=1,000 + 300 jargon (seed 0, served) | 0.566 | 0.662 | 0.959 | 0.286 | 0.519 | 0.210 | 0.864 | 0.194 | 0.995 | 1.320 |
| Gemini 3.5 Flash Lite (hosted) | 0.551 | 0.325 | 0.854 | 0.319 | 0.366 | 0.345 | 0.752 | 0.306 | 1.000 | 0.706 |

## Jargon probe (20 hand-written modern emails, AI-written labels)

| Model | Asks F1 | Owner acc. | Due EM | Meetings F1 | Shared F1 | People F1 | needs_reply acc. | Invented-ask rate | Valid JSON | s / email |
|---|---|---|---|---|---|---|---|---|---|---|
| Base 0-shot | 0.286 | 0.333 | 0.333 | 0.364 | 0.348 | 0.400 | 0.700 | 0.000 | 1.000 | 0.580 |
| Base 3-shot | 0.250 | 0.500 | 0.000 | 0.333 | 0.857 | 0.348 | 0.550 | 0.000 | 0.700 | 0.794 |
| Tuned, MailEx only (seed 0) | 0.800 | 0.750 | 0.583 | 0.333 | 0.240 | 0.244 | 0.950 | 0.300 | 1.000 | 1.050 |
| Tuned + 300 jargon (seed 0, served) | 0.889 | 0.750 | 0.750 | 0.333 | 0.400 | 0.667 | 0.950 | 0.100 | 0.950 | 0.990 |
| Gemini 3.5 Flash Lite (hosted) | 0.923 | 0.750 | 0.417 | 0.909 | 0.800 | 0.960 | 0.950 | 0.100 | 1.000 | 1.384 |

## Summary faithfulness (Gemini judge, 50 test emails)

Judge agreement with 28 human-rated dev summaries: 0.679

| Model | Summaries judged | Faithful (of judged) | Faithful (of all 50 emails) |
|---|---|---|---|
| Base 3-shot | 42 | 0.643 | 0.540 |
| Tuned, MailEx only (seed 0) | 50 | 0.800 | 0.800 |
| Tuned + 300 jargon (seed 0, served) | 49 | 0.898 | 0.880 |
| Gemini 3.5 Flash Lite (hosted) | 50 | 0.940 | 0.940 |
