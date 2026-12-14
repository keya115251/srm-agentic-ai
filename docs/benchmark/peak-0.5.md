# Curve-matching benchmark: peak-0.5

Matcher options: `--peak-weight 0.5`

24 of 24 targets matched. Score = nRMSE + 0.5|impulse err| + 0.5|burn time err| (the standard score, even when the matcher ranked with --peak-weight); shape = nRMSE alone.

| | median | mean | 90th pct | worst |
|---|---|---|---|---|
| score | 0.081 | 0.117 | 0.241 | 0.369 |
| shape | 0.072 | 0.102 | 0.197 | 0.290 |
| abs peak thrust err | 0.012 | 0.047 | 0.082 | 0.378 |

| target | best design | score | shape | peak | impulse | burn time |
|---|---|---|---|---|---|---|
| I AeroTech I305FJ | Star | 0.041 | 0.037 | -0.4% | -0.5% | -0.3% |
| M Cesaroni 8187M1545-P | Star | 0.053 | 0.047 | -1.3% | +0.2% | -0.9% |
| F AeroTech F39T | Finocyl | 0.057 | 0.042 | -2.7% | -0.3% | -2.8% |
| J Gorilla J535BT | Star | 0.063 | 0.056 | +0.1% | -0.5% | -0.8% |
| N Cesaroni 17631N3800-P | Stack BATES-Finocyl | 0.064 | 0.059 | +0.3% | -0.1% | -0.9% |
| M Gorilla M1665WC | Star | 0.064 | 0.061 | -0.5% | -0.4% | -0.1% |
| J Cesaroni 867J244-14A | BATES | 0.064 | 0.059 | -0.0% | -0.1% | -1.0% |
| K Animal 1852K580-P | Star | 0.069 | 0.066 | -8.2% | -0.0% | -0.6% |
| L Cesaroni 3683L851-P | Star | 0.074 | 0.074 | +0.1% | +0.0% | +0.0% |
| H AeroTech H283ST-15A | Stack BATES-Finocyl-Finocyl | 0.077 | 0.067 | -3.3% | -2.1% | +0.0% |
| I AeroTech I435T | Finocyl | 0.079 | 0.063 | -8.2% | +0.6% | +2.6% |
| K AMW K950ST (K950) | Stack Finocyl-BATES-Star | 0.079 | 0.071 | +0.6% | -0.3% | +1.3% |
| J AeroTech HP-J270W | Finocyl | 0.082 | 0.074 | -0.6% | +0.1% | -1.4% |
| L AeroTech L2500ST | Finocyl | 0.083 | 0.064 | -0.9% | -1.7% | +2.1% |
| F Roadrunner F45 | Star | 0.089 | 0.079 | -2.7% | +0.5% | -1.4% |
| H Cesaroni 286H100-15A | Finocyl | 0.096 | 0.072 | +6.6% | -1.8% | -2.9% |
| G AeroTech G77R | Finocyl | 0.102 | 0.097 | +0.7% | -1.0% | +0.0% |
| N Gorilla N2717WC | Stack BATES-Finocyl-Star | 0.133 | 0.124 | +1.3% | -1.7% | -0.1% |
| M Gorilla M1085WC | Stack EndBurner-Star | 0.155 | 0.150 | -1.8% | +0.8% | +0.2% |
| N Cesaroni 14005N1100-P | BATES | 0.178 | 0.154 | -27.4% | +0.7% | -4.1% |
| G Loki G70-CT | BATES | 0.189 | 0.174 | -5.2% | -0.0% | -2.9% |
| K AeroTech K62N | Stack EndBurner-Finocyl | 0.263 | 0.255 | -1.0% | -1.4% | -0.4% |
| G AeroTech G11 | Stack EndBurner-Star | 0.279 | 0.207 | +1.1% | -13.6% | -0.9% |
| F AeroTech F16-RCJ | EndBurner | 0.369 | 0.290 | -37.8% | -0.2% | -15.6% |
