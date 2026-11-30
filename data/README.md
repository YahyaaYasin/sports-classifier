# Data

The real dataset (survey responses from CSC311 students) is private and is not in this repository. Do not commit it.

To reproduce the results, place the course CSV here as `data/responses.csv`. `.gitignore` keeps it out of git.

`sample_synthetic.csv` has six invented rows in the same format, for running `network/pred.py`. They are not real responses.

## Format

One row per (student, sport). Columns, in order:

| Column | Type | Example |
|---|---|---|
| `id` | integer, one per student (optional at prediction time) | `17` |
| How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy. | number 0–10 | `6` |
| Success in this sport depends heavily on strategy and planning. | Strongly disagree / Disagree / Neutral / Agree / Strongly agree | `Agree` |
| Players must be comfortable with a high risk of injury. | same scale | `Neutral` |
| Individual brilliance can outweigh teamwork in this sport. | same scale | `Disagree` |
| Where might you play this sport? | comma-separated options: Indoor facility, Outdoor public space, School or university facility, Community recreation facility, Private sports facility, At home or nearby, Others | `Indoor facility,School or university facility` |
| During which seasons would you be most likely to play this sport recreationally in Toronto? | comma-separated: Winter, Spring, Summer, Fall | `Winter,Fall` |
| What types of music do you most associate with this sport? | comma-separated: Pop, Rock, Hip-hop or rap, Electronic or dance, Country, Latin, Classical or jazz, Folk or traditional, Other, No particular type | `Hip-hop or rap` |
| What foods and drinks do you associate with watching this sport in the place or culture you know best? | free text | `Nachos and wings` |
| What colour do you associate with this sport? | free text | `Orange` |
| Which song do you associate with this sport? | free text | `Remember the Name` |
| How do you feel when you watch this sport? | free text | `Excited` |
| How much would you be willing to pay for a decent seat at a professional competition of this sport? | free text, usually a number | `$100-$200` |
| `label` | Baseball / Basketball / Soccer (optional at prediction time) | `Basketball` |

If a header is spelled slightly differently, `pred.py` falls back to column position among the 12 question columns.
