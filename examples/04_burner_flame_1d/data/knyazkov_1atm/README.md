# H2/O2/Ar burner profiles at 1 atm

Source: D. A. Knyazkov, A. M. Dmitriev, T. A. Bolshova, V. M. Shvartsberg,
A. G. Shmakov and O. P. Korobeinichev, [Structure of premixed H2/O2/Ar flames
at 1–5 atm studied by molecular beam mass spectrometry and numerical simulation](https://doi.org/10.1016/j.proci.2016.07.109),
*Proceedings of the Combustion Institute* 36 (2017), 1233–1240.
Please cite the original study when using these data.

These CSV files are the 1 atm subset extracted from the workbook
`Experimental data.xls` used in this project. The workbook SHA-256 is
`c3b4d06ecfcd93f038c179062de3ecc7207eb2cedf554a9963d0df54b8bafcde`.
Source sheet, row and column information is retained where available.
The files preserve the original sampling locations; no common grid was imposed.

| File | Contents | Use in the supplied experimental run |
| --- | --- | --- |
| [temperature.csv](temperature.csv) | 57 temperatures in K | All 57 values enter the observation loss |
| [species.csv](species.csv) | 8 species at 25 heights, 166 reported values and 34 missing entries | H2, O2, H2O and OH for training (100 values); H, O, HO2 and H2O2 for evaluation only (66 values) |

`hab_mm` is height above the burner in millimetres. Species values are mole
fractions, not percentages. Missing measurements are excluded, not set to zero.
Two H2 readings at 2.7 and 3.2 mm are negative. The reader warns and retains
the recorded signals; the network still predicts nonnegative mass fractions.
The Cantera pretraining data are generated separately and include all species.

See the [burner example](../../README.md) for commands and feed conditions.
