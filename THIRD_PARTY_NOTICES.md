# Sources and attribution

These examples adapt the authors' autoignition, counterflow, freely propagating and burner-stabilized flame workflows. The examples share a differentiable gas model and network. The 1D code differentiates the spatial fluxes directly with PyTorch. The original training campaigns, experimental workbook and checkpoints are not included.

- [Hydrogen mechanism](mechanisms/h2_li_19.yaml) for examples 01–03: J. Li, Z. Zhao, A. Kazakov and F. L. Dryer, [An updated comprehensive kinetic model of hydrogen combustion](https://doi.org/10.1002/kin.20026), Int. J. Chem. Kinet. 36 (2004), 566–575. The YAML header identifies the conversion from `h2_li_19.cti`.
- [Burner mechanism](mechanisms/h2_li_19_ar.yaml) for example 04: a project adaptation of the same hydrogen kinetics replacing N2 with inert Ar. The Ar thermodynamic and transport coefficients come from the AR entry in `sandiego_19_nh3h2.yaml`. Ar uses the default third-body efficiency of 1. The Arrhenius parameters are unchanged.
- [Experimental data](examples/04_burner_flame_1d/data/knyazkov_1atm/README.md) for example 04: D. A. Knyazkov, A. M. Dmitriev, T. A. Bolshova, V. M. Shvartsberg, A. G. Shmakov and O. P. Korobeinichev, [Structure of premixed H2/O2/Ar flames at 1–5 atm studied by molecular beam mass spectrometry and numerical simulation](https://doi.org/10.1016/j.proci.2016.07.109), Proc. Combust. Inst. 36 (2017), 1233–1240. The bundled CSV files contain only the 1 atm temperature and species profiles.
- The research implementation acknowledges FlamePINN-1D (J. Wu et al., Combustion and Flame, 2025), DeepXDE, PyTorch and Cantera. The network source also retains its weight-factorization and modified-MLP literature references.

Please cite the original sources when using these materials. Third-party code, mechanisms and measurements remain subject to their respective terms.
