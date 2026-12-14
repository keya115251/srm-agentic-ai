# Curve-matching benchmark: curve-model

Matcher options: `(defaults)`

24 of 24 targets matched. Score = nRMSE + 0.5|impulse err| + 0.5|burn time err| (the standard score, even when the matcher ranked with --peak-weight); shape = nRMSE alone.

| | median | mean | 90th pct | worst |
|---|---|---|---|---|
| score | 0.071 | 0.109 | 0.238 | 0.356 |
| shape | 0.061 | 0.099 | 0.229 | 0.306 |
| abs peak thrust err | 0.040 | 0.079 | 0.214 | 0.418 |

| target | best design | score | shape | peak | impulse | burn time |
|---|---|---|---|---|---|---|
| I AeroTech I305FJ | Star | 0.039 | 0.036 | -1.0% | -0.5% | +0.0% |
| J Gorilla J535BT | Finocyl | 0.046 | 0.042 | -4.0% | -0.1% | -0.8% |
| M Cesaroni 8187M1545-P | Star | 0.050 | 0.048 | -2.0% | -0.0% | -0.6% |
| K Animal 1852K580-P | Stack EndBurner-Star-Star | 0.054 | 0.044 | -17.1% | +0.2% | -1.9% |
| M Gorilla M1665WC | Star | 0.055 | 0.045 | +3.9% | -0.4% | -1.6% |
| N Cesaroni 17631N3800-P | Finocyl | 0.058 | 0.056 | -2.2% | +0.4% | +0.0% |
| L Cesaroni 3683L851-P | Finocyl | 0.058 | 0.052 | -7.7% | -0.3% | +1.0% |
| F AeroTech F39T | Finocyl | 0.059 | 0.044 | +0.0% | +0.1% | -2.8% |
| K AMW K950ST (K950) | Stack Finocyl-Finocyl-BATES | 0.062 | 0.059 | -4.2% | -0.2% | +0.5% |
| F Roadrunner F45 | BATES | 0.063 | 0.052 | -1.5% | -0.5% | -1.8% |
| J Cesaroni 867J244-14A | BATES | 0.064 | 0.056 | +0.3% | -0.4% | -1.1% |
| J AeroTech HP-J270W | Finocyl | 0.069 | 0.068 | -1.7% | -0.0% | -0.2% |
| I AeroTech I435T | Finocyl | 0.072 | 0.054 | -11.4% | +0.1% | +3.5% |
| H AeroTech H283ST-15A | Stack BATES-Finocyl-Finocyl | 0.076 | 0.063 | -3.2% | -2.0% | +0.7% |
| L AeroTech L2500ST | Stack Finocyl-BATES | 0.079 | 0.076 | -3.7% | -0.1% | -0.5% |
| G AeroTech G77R | Finocyl | 0.097 | 0.097 | +2.0% | -0.0% | +0.0% |
| H Cesaroni 286H100-15A | Finocyl | 0.109 | 0.097 | -4.7% | -0.8% | -1.6% |
| N Gorilla N2717WC | Stack BATES-Finocyl-Star | 0.117 | 0.114 | +4.3% | +0.4% | +0.1% |
| M Gorilla M1085WC | Star | 0.130 | 0.126 | -5.7% | +0.0% | -0.8% |
| N Cesaroni 14005N1100-P | BATES | 0.177 | 0.166 | -31.9% | -0.8% | -1.5% |
| G Loki G70-CT | BATES | 0.182 | 0.174 | -9.4% | -0.0% | +1.5% |
| K AeroTech K62N | Stack EndBurner-Finocyl | 0.263 | 0.260 | +2.5% | -0.1% | -0.5% |
| G AeroTech G11 | Stack EndBurner-Star | 0.273 | 0.252 | +23.2% | -3.2% | -0.9% |
| F AeroTech F16-RCJ | EndBurner | 0.356 | 0.306 | -41.8% | -0.2% | -9.7% |
