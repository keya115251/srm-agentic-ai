# What drives the surrogates (SHAP), checked against the simulator

Shares are mean |SHAP value| per input as a fraction of the total, over designs drawn uniformly inside each surrogate's training ranges. The simulator column is the swap test (surrogate/shap_explain.py): each input of a design is replaced by its value in another valid design and openMotor is re-run. rho is the Spearman rank agreement with the simulator; near 1 means the SHAP ranking is also the physics ranking, low or negative means it is a statement about the surrogate only.

## BATES

**Peak thrust** (rho SHAP vs simulator 0.20, surrogate vs simulator 1.00)

| input | SHAP share | simulator share |
|---|---|---|
| length | 45% | 57% |
| throat | 20% | 7% |
| diameter | 13% | 8% |
| exit | 10% | 10% |
| coreDiameter | 8% | 5% |
| inhibitedEnds | 5% | 13% |

Model features it leans on most: AbMax 48%, KnMax 26%, exit 8%, Kn0 7%, length 6%, expRatio 3%.

**Impulse** (rho SHAP vs simulator 0.94, surrogate vs simulator 1.00)

| input | SHAP share | simulator share |
|---|---|---|
| length | 34% | 46% |
| diameter | 30% | 19% |
| coreDiameter | 14% | 17% |
| throat | 11% | 4% |
| exit | 10% | 10% |
| inhibitedEnds | 2% | 4% |

Model features it leans on most: propVol 58%, exit 11%, KnMax 10%, Kn0 8%, length 4%, expRatio 3%.

**Peak pressure** (rho SHAP vs simulator 0.77, surrogate vs simulator 1.00)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 59% | 26% |
| length | 25% | 50% |
| diameter | 8% | 9% |
| coreDiameter | 4% | 4% |
| inhibitedEnds | 3% | 10% |
| exit | 1% | 2% |

Model features it leans on most: KnMax 95%, Kn0 3%, expRatio 1%, exit 0%, inhibitedEnds 0%, portThroat 0%.

**Peak kn** (rho SHAP vs simulator 0.77, surrogate vs simulator 1.00)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 57% | 27% |
| length | 26% | 49% |
| diameter | 8% | 9% |
| coreDiameter | 4% | 4% |
| inhibitedEnds | 4% | 10% |
| exit | 1% | 2% |

Model features it leans on most: KnMax 96%, Kn0 2%, expRatio 1%, exit 0%, portThroat 0%, Ab0 0%.

## Finocyl

**Peak thrust** (rho SHAP vs simulator 0.87, surrogate vs simulator 0.97)

| input | SHAP share | simulator share |
|---|---|---|
| length | 42% | 40% |
| finLength | 17% | 11% |
| throat | 12% | 9% |
| numFins | 9% | 10% |
| coreDiameter | 7% | 6% |
| diameter | 6% | 6% |
| exit | 5% | 6% |
| inhibitedEnds | 2% | 8% |
| finWidth | 1% | 4% |

Model features it leans on most: Ab0 27%, length 21%, Kn0 17%, propVol 9%, inhibitedEnds 6%, exit 4%.

**Impulse** (rho SHAP vs simulator 0.95, surrogate vs simulator 0.93)

| input | SHAP share | simulator share |
|---|---|---|
| length | 37% | 40% |
| diameter | 24% | 22% |
| coreDiameter | 10% | 9% |
| exit | 8% | 7% |
| finWidth | 7% | 6% |
| throat | 7% | 6% |
| finLength | 6% | 6% |
| numFins | 2% | 3% |
| inhibitedEnds | 0% | 1% |

Model features it leans on most: propVol 63%, Kn0 11%, exit 11%, length 5%, finWeb 2%, expRatio 1%.

**Peak pressure** (rho SHAP vs simulator 0.93, surrogate vs simulator 0.98)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 43% | 33% |
| length | 28% | 29% |
| finLength | 11% | 9% |
| numFins | 6% | 9% |
| coreDiameter | 4% | 6% |
| diameter | 4% | 4% |
| inhibitedEnds | 2% | 7% |
| finWidth | 1% | 2% |
| exit | 0% | 0% |

Model features it leans on most: Kn0 66%, inhibitedEnds 8%, length 5%, perim0 5%, finWeb 3%, throat 2%.

**Peak kn** (rho SHAP vs simulator 0.95, surrogate vs simulator 1.00)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 42% | 33% |
| length | 29% | 32% |
| finLength | 11% | 9% |
| numFins | 6% | 8% |
| coreDiameter | 4% | 5% |
| diameter | 4% | 4% |
| inhibitedEnds | 2% | 7% |
| finWidth | 1% | 2% |
| exit | 0% | 0% |

Model features it leans on most: Kn0 67%, inhibitedEnds 8%, length 5%, perim0 5%, finWeb 4%, finWidth 2%.

## Hybrid

**Peak thrust** (rho SHAP vs simulator 0.96, surrogate vs simulator 0.96)

| input | SHAP share | simulator share |
|---|---|---|
| batesLength | 23% | 27% |
| finocylLength | 21% | 21% |
| throat | 16% | 10% |
| diameter | 11% | 7% |
| finLength | 9% | 10% |
| batesCoreDiameter | 7% | 7% |
| numFins | 5% | 7% |
| exit | 3% | 5% |
| finocylCoreDiameter | 3% | 3% |
| finWidth | 1% | 4% |

Model features it leans on most: Ab0 56%, Kn0 22%, propVol 7%, batesLength 4%, expRatio 4%, finocylLength 4%.

**Impulse** (rho SHAP vs simulator 0.90, surrogate vs simulator 0.99)

| input | SHAP share | simulator share |
|---|---|---|
| batesLength | 28% | 36% |
| diameter | 28% | 22% |
| finocylLength | 15% | 12% |
| batesCoreDiameter | 9% | 7% |
| throat | 6% | 5% |
| finocylCoreDiameter | 3% | 4% |
| finLength | 3% | 4% |
| finWidth | 3% | 4% |
| exit | 2% | 4% |
| numFins | 2% | 2% |

Model features it leans on most: propVol 83%, Kn0 8%, expRatio 4%, batesLength 3%, finWeb 1%, batesWeb 0%.

**Peak pressure** (rho SHAP vs simulator 0.92, surrogate vs simulator 0.99)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 50% | 32% |
| batesLength | 13% | 21% |
| finocylLength | 13% | 17% |
| diameter | 7% | 6% |
| finLength | 6% | 8% |
| batesCoreDiameter | 5% | 6% |
| numFins | 4% | 6% |
| finocylCoreDiameter | 2% | 2% |
| finWidth | 1% | 4% |
| exit | 0% | 0% |

Model features it leans on most: Kn0 92%, batesLength 1%, finocylLength 1%, numFins 1%, finLength 1%, fluxProxy 1%.

**Peak kn** (rho SHAP vs simulator 0.96, surrogate vs simulator 0.98)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 51% | 31% |
| batesLength | 13% | 21% |
| finocylLength | 13% | 16% |
| diameter | 7% | 7% |
| finLength | 6% | 8% |
| batesCoreDiameter | 5% | 5% |
| numFins | 3% | 6% |
| finocylCoreDiameter | 2% | 2% |
| finWidth | 1% | 3% |
| exit | 0% | 0% |

Model features it leans on most: Kn0 93%, batesLength 1%, finocylLength 1%, numFins 1%, fluxProxy 1%, finLength 1%.

## Star

**Peak thrust** (rho SHAP vs simulator 0.76, surrogate vs simulator 0.93)

| input | SHAP share | simulator share |
|---|---|---|
| length | 42% | 38% |
| throat | 15% | 12% |
| pointLength | 14% | 14% |
| numPoints | 9% | 14% |
| diameter | 8% | 5% |
| pointWidth | 5% | 7% |
| exit | 4% | 4% |
| inhibitedEnds | 2% | 7% |

Model features it leans on most: Ab0 30%, length 21%, Kn0 20%, propVol 8%, inhibitedEnds 5%, exit 3%.

**Impulse** (rho SHAP vs simulator 0.79, surrogate vs simulator 0.98)

| input | SHAP share | simulator share |
|---|---|---|
| length | 42% | 48% |
| diameter | 28% | 21% |
| exit | 8% | 6% |
| throat | 7% | 7% |
| pointLength | 7% | 6% |
| pointWidth | 5% | 7% |
| numPoints | 2% | 4% |
| inhibitedEnds | 1% | 1% |

Model features it leans on most: propVol 63%, Kn0 12%, exit 10%, length 5%, tipWeb 3%, expRatio 1%.

**Peak pressure** (rho SHAP vs simulator 0.93, surrogate vs simulator 0.93)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 45% | 32% |
| length | 28% | 30% |
| pointLength | 10% | 11% |
| numPoints | 6% | 10% |
| diameter | 5% | 6% |
| pointWidth | 4% | 5% |
| inhibitedEnds | 2% | 6% |
| exit | 0% | 0% |

Model features it leans on most: Kn0 69%, inhibitedEnds 8%, perim0 5%, length 4%, tipWeb 3%, throat 2%.

**Peak kn** (rho SHAP vs simulator 0.93, surrogate vs simulator 0.93)

| input | SHAP share | simulator share |
|---|---|---|
| throat | 45% | 33% |
| length | 29% | 28% |
| pointLength | 9% | 11% |
| numPoints | 6% | 10% |
| diameter | 5% | 6% |
| pointWidth | 4% | 5% |
| inhibitedEnds | 2% | 6% |
| exit | 0% | 0% |

Model features it leans on most: Kn0 71%, inhibitedEnds 8%, perim0 5%, tipWeb 3%, length 3%, propVol 2%.

