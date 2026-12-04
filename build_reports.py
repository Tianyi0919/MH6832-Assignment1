"""Generate matching English/Chinese LaTeX reports and CSV tables from saved results.

Use --compile to additionally build PDFs (pdfLaTeX and XeLaTeX required).
"""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS, REPORTS = ROOT/'results', ROOT/'reports'


def load(name):
    return json.loads((RESULTS/(name+'.json')).read_text(encoding='utf-8'))


def csv_file(name, rows):
    with (RESULTS/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate():
    a,b,c = load('task1'),load('task2'),load('task3')
    REPORTS.mkdir(exist_ok=True)
    csv_file('table1.csv',b['table1'])
    csv_file('table2.csv',c['table2'])
    checkpoints = [{"run": r['kind'],"epsilon":r['epsilon'],"episode":s['episode'],
                    "value_x0":s['value_x0'],"gap":s['gap'],"greedy_x0":s['portfolio_x0']}
                   for r in c['runs'] for s in r['snapshots']]
    csv_file('checkpoints.csv',checkpoints)
    csv_file('pilot.csv',c['pilot'])
    table1 = '\n'.join(f"{row['wealth']} & {row['initial']} & {row['first_improvement']} & {row['final']} \\\\"
                       for row in b['table1'] if row['wealth'] in [20,40,64])
    table2_en = '\n'.join(f"{label} & {row['lower_fraction']:.4f} & {row['upper_fraction']:.4f} & {row['mean_weeks']:.4f} \\\\"
                          for label,row in zip(['Greedy after ES',r'$\varepsilon$-greedy ($\varepsilon=0.25$)'],c['table2']))
    table2_zh = table2_en.replace('Greedy after ES','ES 后的贪心策略')
    replacements = {
        '@VI_VALUE@':f"{a['final_value_x0']:.9f}", '@VI_SWEEPS@':str(a['sweeps']),
        '@PI_VALUE@':f"{b['final_value_x0']:.9f}", '@PI_ROUNDS@':str(b['final_round']),
        '@VI_DELTA@':f"{a['last_delta']:.2e}".replace('e-','\\times10^{-')+'}',
        '@TABLE1@':table1,'@TABLE2_EN@':table2_en,'@TABLE2_ZH@':table2_zh,
        '@GAPS@':', '.join(f"{r['snapshots'][-1]['gap']:.6f}" for r in c['runs']),
        '@FIRSTLAST@':'; '.join(f"{label}: {r['snapshots'][0]['portfolio_x0']}"+r'$\to$'+r['snapshots'][-1]['portfolio_x0']
                              for label,r in zip(['ES',r'$\varepsilon=0.05$',r'$\varepsilon=0.25$'],c['runs'])),
        '@N@':f"{c['runs'][0]['episodes']:,}", '@TESTN@':f"{c['table2'][0]['episodes']:,}",
    }
    for language in ['en','zh']:
        body = (ROOT/'templates'/f'report_{language}.tex.in').read_text(encoding='utf-8')
        for key,value in replacements.items():
            body = body.replace(key,value)
        if '@' in body:
            raise ValueError('Unexpanded report token')
        (REPORTS/f'report_{language}.tex').write_text(body,encoding='utf-8')
    print('Generated English/Chinese LaTeX reports and CSV tables.')


def compile_reports():
    for language,engine in [('en','pdflatex'),('zh','xelatex')]:
        if shutil.which(engine) is None:
            raise RuntimeError(f'{engine} is not on PATH; the .tex sources are available in reports/.')
        for _ in range(2):
            process = subprocess.run([engine,'-interaction=nonstopmode','-halt-on-error',f'report_{language}.tex'],
                                     cwd=REPORTS,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            (REPORTS/f'compile_{language}.txt').write_bytes(process.stdout)
            if process.returncode:
                raise RuntimeError(f'{engine} failed; inspect reports/compile_{language}.txt')
        print(f'Compiled reports/report_{language}.pdf')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile',action='store_true')
    args = parser.parse_args()
    generate()
    if args.compile:
        compile_reports()
