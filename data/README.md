# Data: fruit yield and fruit-set / fruit-quality traits of Sikkim mandarin

`data.csv` holds 30 rows, one per treatment (T1–T30), and nine variables. Each
value is the mean of three replicate trees (one tree per replication), so the
treatment mean is the unit of analysis (n = 30). Trees were 10–15 years old,
in an orchard adopted by the ICAR Research Complex for NEH Region, Sikkim Centre,
at Lingey Payong, Sikkim, India (27°22′28.29″ N, 88°26′29.29″ E, 1100 m a.s.l.).
Data were collected at the post-bloom stage (March–April) and at fruit maturity
(November–December).

| Column        | Variable                 | Unit            | Notes                                             |
|---------------|--------------------------|-----------------|---------------------------------------------------|
| (first)       | Treatment code           | —               | T1–T30                                            |
| `Yield (kg)`  | Fruit yield              | kg per tree     | response variable                                 |
| `PBFS (%)`    | Post-bloom fruit set     | %               | fruitlets set / flowers on tagged shoots × 100    |
| `TSS ?B`      | Total soluble solids     | °Brix           | refractometer (`?` is the degree sign, lost in an earlier encoding) |
| `PH`          | Juice pH                 | —               | digital pH meter                                  |
| `ACIDITY (%)` | Titratable acidity (TA)  | %               | titration                                         |
| `FW (g)`      | Fruit weight             | g               | electronic balance, representative fruit sample   |
| `FD (cm)`     | Fruit diameter           | cm              | callipers, same sample                            |
| `NS`          | Number of seeds per fruit| count           | same sample                                       |
| `PHFS (%)`    | Pre-harvest fruit set    | %               | fruits retained before harvest / flowers on tagged shoots × 100 |

The column names are kept exactly as in the file used for the paper, so that the
code reads it unchanged.

Licence: CC BY 4.0. The archived copy of this dataset is on Zenodo:
https://doi.org/10.5281/zenodo.25038699
