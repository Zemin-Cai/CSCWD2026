
### From Collaboration to Cognition: Mapping a Decade of Thematic Evolution in IEEE CSCWD(2015–2025)
- `bibs_process.py`: parse BibTeX files and produce a consolidated titles CSV
- `main.py`: run basic statistics and generate figures/tables

1) Folders to set
- In `bibs_process.py` :
  - Input: `bibs_dir` (place all CSCWD BibTeX files here)
  - Output: `output_dir` (script writes `titles_all.csv`, `titles_by_year.json`)
- In `main.py` set your paths:
```python
csv_path、output_dir（save images and csvs）
```

2) Data download
- From `dblp` search and export CSCWD main-conference BibTeX for years 2015–2025, then put all `.bib` files under `codes/bibs/`.
- Link: [https://dblp.org/](https://dblp.org/)

3) Run order
- Step A: build titles
```bash
python bibs_process.py
```
  Outputs: `titles_all.csv`

- Step B (manual clean – important): open `titles_all.csv` and delete “Proceedings/Preface”-type rows that are not paper titles, e.g.
  `2025,DBLP:conf/cscwd/2025,"28th International Conference on Computer Supported Cooperative Work in Design...",proceedings,...`

- Step C: run analysis and plotting
```bash
python main.py
```
  Figures and tables will be written to `output_dir` you set in `main.py`.