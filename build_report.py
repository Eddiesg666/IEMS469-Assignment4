"""Generate a readable US Letter, 1-inch-margin, 12pt body report, <=10 pages.
Final mode requires completed GA+BO selected-model tests and a traceable course dataset.
Supports either the four standalone A4 arrays OR digit-filtered A3 course arrays.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate,Paragraph,Image,Table,TableStyle,PageBreak,Spacer,KeepTogether
from reportlab.pdfbase.pdfmetrics import stringWidth

NAVY=colors.HexColor('#173756');TEAL=colors.HexColor('#147a73')
S=getSampleStyleSheet()
S.add(ParagraphStyle(name='TitleA4',fontName='Helvetica-Bold',fontSize=18,leading=22,spaceAfter=12,textColor=NAVY))
S.add(ParagraphStyle(name='HeadingA4',fontName='Helvetica-Bold',fontSize=14,leading=18,spaceBefore=5,spaceAfter=9,textColor=NAVY))
S.add(ParagraphStyle(name='BodyA4',fontName='Helvetica',fontSize=12,leading=16,spaceAfter=9))
S.add(ParagraphStyle(name='SmallA4',fontName='Helvetica',fontSize=12,leading=15,spaceAfter=6))
S.add(ParagraphStyle(name='CaptionA4',fontName='Helvetica-Oblique',fontSize=12,leading=15,alignment=TA_CENTER,spaceAfter=10))
S.add(ParagraphStyle(name='CellA4',fontName='Helvetica',fontSize=12,leading=14))
S.add(ParagraphStyle(name='CellHeaderA4',fontName='Helvetica-Bold',fontSize=12,leading=14,textColor=colors.white))


def P(txt,style='BodyA4'):return Paragraph(str(txt),S[style])
def H(txt):return P(txt,'HeadingA4')
def b(text):return escape(str(text))
def tab(rows,widths=None):
    if widths is None:widths=[468/len(rows[0])]*len(rows[0])
    entries=[]
    for j,row in enumerate(rows):entries.append([P(b(x),'CellHeaderA4' if j==0 else 'CellA4') for x in row])
    t=Table(entries,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#eff4f7')]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),7),
        ('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),
        ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    return t

def figure(path, width=464, maxheight=230,caption=''):
    path=Path(path)
    if not path.exists():return [P('Figure pending: '+b(path.name))]
    with PILImage.open(path) as im: w,h=im.size
    scale=min(width/w,maxheight/h)
    result=[Image(str(path),width=w*scale,height=h*scale,hAlign='CENTER')]
    if caption:result.append(P(caption,'CaptionA4'))
    return result

def load_json(p):
    p=Path(p);return json.loads(p.read_text()) if p.exists() else None

def footer(canvas,doc):
    canvas.saveState();canvas.setStrokeColor(colors.HexColor('#b3c2cb'))
    canvas.line(72,64,540,64);canvas.setFont('Helvetica',9)
    canvas.drawString(72,50,'IEMS 469 | Assignment 4 | AutoML')
    canvas.drawRightString(540,50,'Page '+str(doc.page));canvas.restoreState()

def generate(data='private_data',root='runs',username='Eddiesg666',repo='IEMS469-Assignment4',
             final=False,allow_derived=False,outfile=None):
    data=Path(data);root=Path(root)
    md=load_json(data/'metadata.json')
    if not md:raise RuntimeError('Prepare dataset first: python data.py ...')
    source=md['source'];official=source in ('official_four_npy','official_assignment3_two_npy_digit_subset')
    ga=load_json(root/'ga'/'selection.json');bo=load_json(root/'bo'/'selection.json')
    ga_result=load_json(root/'ga'/'final.json');bo_result=load_json(root/'bo'/'final.json')
    val=load_json(root/'validation.json')
    bo_check=load_json(root/'validation_bo.json')
    completed=all([ga,bo,ga_result,bo_result,val and val.get('all_pass')])
    data_sha=md['train_source_sha256'][:12]
    for name,sel,fin in [('GA',ga,ga_result),('BO',bo,bo_result)]:
        if sel and sel.get('fitness_cache_signature') and not sel['fitness_cache_signature'].startswith(data_sha):
            raise RuntimeError(f'{name} selection belongs to another dataset. Rerun the search.')
        if fin and fin.get('dataset_sha256') and not fin['dataset_sha256'].startswith(data_sha):
            raise RuntimeError(f'{name} FINAL TEST belongs to another dataset. Rerun finalize.')
    if final and not completed:
        raise RuntimeError('Cannot generate FINAL: BO or final-model evaluations or validation missing. Run BO and finalize.')
    if final and not official and not allow_derived:
        raise RuntimeError('Unknown/nonverified dataset provenance; prepare from course train_data.npy/test_data.npy with --mode two or the four A4 arrays, or explicitly pass --allow-derived.')
    status='FINAL' if final else 'DRAFT'
    if outfile is None:outfile='assignment4_report.pdf' if final else 'assignment4_report_DRAFT.pdf'
    doc=SimpleDocTemplate(outfile,pagesize=letter,topMargin=72,bottomMargin=72,
                          leftMargin=72,rightMargin=72,allowSplitting=0)
    st=[]
    def add(*parts):
        for item in parts:
            if isinstance(item,list):st.extend(item)
            else:st.append(item)
    def nextpage():st.append(PageBreak())
    
    # 1 - overview, runbook
    add(P('Assignment 4: AutoML - Genetic and Bayesian Optimization','TitleA4'),
        P('IEMS 469 | Advanced Algorithms for Machine Learning'),
        P('<b>GitHub username:</b> '+b(username)+' | <b>Repository:</b> '+b(repo)),
        P('<b>Public source:</b> https://github.com/'+b(username)+'/'+b(repo)),
        P('<b>Report status:</b> '+status+(' - missing BO evaluation' if not completed else '')),
        H('Experimental scope and source provenance'),
        P('Optimize batch size B in [16, 1024] and one of {ReLU, sigmoid, tanh}, using mini-batch SGD. Every search objective is the <b>validation macro-averaged F1 score</b> of an early-stopped classifier. Test data are untouched during either search.'),
        P(('The data come from the instructor-provided Assignment 3 files <b>train_data.npy</b> (100 writer records) and <b>test_data.npy</b> (one held-out record). Each record contains images and labels for 62 EMNIST classes; only digit labels 0-9 are retained for this Assignment 4 experiment. The four array filenames mentioned in the A4 text were not present in the supplied course download.' if source=='official_assignment3_two_npy_digit_subset' else ('The data originated from four instructor-provided standalone Assignment 4 NumPy arrays.' if source=='official_four_npy' else 'Provisional digit-only subset filtered from Assignment 3; provenance not independently verified against the instructor-provided files.'))),
        tab([['Dataset partition','Images'],['Training (80%)',md['train_n']],['Validation (20%)',md['val_n']],['Held-out test (never used in tuning)',md['test_n']]],[316,152]),
        H('Reproduction instructions'),
        P('Install dependencies: <font name="Courier">python -m pip install -r requirements.txt</font>'),
        P('Run: <font name="Courier">python -m pytest -q tests/</font>; <font name="Courier">python validate.py</font>'),
        P('Tune: <font name="Courier">python search_ga.py</font>; <font name="Courier">python search_bo.py</font>'),
        P('Test once: <font name="Courier">python finalize.py</font>; make plots: <font name="Courier">python plots.py</font>.'),
        P('A complete, copyable preparation and execution workflow is in README.md.'))
    nextpage()
    # 2 - data & model
    add(H('1. Data split, model and metric'),
        P('Use a seeded, stratified 80/20 split of the development images. The 10 classes are maintained in each split. Class identifiers and normalized pixel values are checked; the separately held-out test file is never loaded in the search objective.'),
        figure(root/'figures'/'digit_distribution.png',maxheight=245,
               caption='Figure 1. Per-class sample counts in the training and validation partitions.'),
        P('The model is a two-layer fully connected network with 784 pixel inputs, 128 hidden units, the chosen hidden activation and 10 output logits. SGD uses learning rate 0.12, momentum 0.8, shuffled mini-batches and cross-entropy.'),
        P('Fitness is macro-F1 = (1/10) sum across digits of 2TP/(2TP+FP+FN). An absent or unpredicted class receives F1=0. Thus a majority-class classifier cannot masquerade as strong performance.'),
        P('For every proposed B and activation, start with the same random initialization and train up to 28 epochs. Monitor validation macro-F1; after at least 10 epochs, stop after five consecutive epochs without an improvement of 0.0015. Restore the best-validation epoch. The cap is reported if the early stop does not trigger.'),
        P('After selecting a configuration from validation results only, retrain a fresh model on train + validation for the chosen best-epoch count and evaluate the held-out test once. Results describe a single training seed; additional seeds are planned as extended validation.'))
    nextpage()
    # 3 - GA method/results
    add(H('2. Genetic algorithm: implementation and search'),
        P('I implemented fitness-proportionate roulette parent selection, binary one-point crossover (cut positions 1..11), bit-flip mutation and age-bounded overlapping survival, without specialized genetic-algorithm software.'),
        P('A 12-bit chromosome encodes a 10-bit batch-size scale (mapped to integer B=16..1024), followed by two activation bits (00 ReLU, 01 sigmoid, 10/11 tanh). The alias is documented because the 2-bit gene has four states but only three activations.'),
        P('At each generation, rank eligible survivors by fitness (youngest breaks ties), discard individuals past maximum age 3, retain at most half, and breed replacements using roulette of shifted nonnegative fitness. Each child has exactly one crossover point and bit flips with probability 0.055. Population=8, generations=8; only the <b>last-generation</b> best is selected.'),
        figure(root/'figures'/'ga_fitness.png',maxheight=210,
               caption='Figure 2. Required GA average and maximum validation F1 by generation.'),
        tab([['GA outcome','Observed value'],
             ['Best of final generation',('B='+str(ga['B'])+', '+ga['activation']) if ga else 'Pending'],
             ['Selected validation macro-F1',f"{ga['fitness']:.4f}" if ga else 'Pending'],
             ['Best validation epoch',str(ga['best_epoch']) if ga else 'Pending']],[278,190]),
        P('Fitness distributions and the complete per-individual chromosome, age and selection history are saved as machine-readable CSV/JSON for validation.'))
    nextpage()
    # 4 GA final
    add(H('3. Genetic algorithm: final model and evidence'),
        P(('The final GA configuration was selected without looking at the test data. A new network was trained on all development images (train + validation) for '+str(ga['best_epoch'])+' epochs.' if ga else 'The GA experiment has not completed.')),
        figure(root/'figures'/'ga_final_train_f1.png',maxheight=230,
               caption='Figure 3. Required training macro-F1 per epoch after GA selection.'),
        tab([['GA final model','Value'],
            ['Activation',ga['activation'] if ga else 'Pending'],
            ['Mini-batch B',str(ga['B']) if ga else 'Pending'],
            ['Training + validation samples',str(ga_result['train_val_n']) if ga_result else 'Pending'],
            ['Held-out test macro-F1',f"{ga_result['test']['macro_f1']:.4f}" if ga_result else 'Pending'],
            ['Held-out test accuracy',f"{ga_result['test']['accuracy']:.4f}" if ga_result else 'Pending']],[294,174]),
        P('Selection is from the last population, not retrospectively from the historical best. Repeated GA configurations reuse their previously computed validation fitness; this does not give them additional SGD training or access to the held-out test.'),
        P('Larger mini-batches require fewer SGD parameter updates per epoch. Accuracy and runtime differences therefore mix the effect of batch size, number of updates and stochastic gradient noise; these are not pure batch-size causal effects under a fixed-epoch budget.'))
    nextpage()
    # 5 BO
    add(H('4. Bayesian optimization: search objective and progress'),
        P('Use the assignment-linked <b>bayesian-optimization</b> package (pinned to version 2.0.4 for Python 3.9). The black-box objective fits the exact same SGD model and returns the best validation macro-F1 attained by convergence or the declared maximum-epoch budget.'),
        P('The package searches continuous log2(B) between 4 and 10 and activation code between 0 and 2. Each probe is decoded into an integer mini-batch B and the nearest of three activation categories. Realized discrete configurations are cached; continuous duplicates may map to the same configuration. Three initial anchor probes ensure every activation is tried, followed by five random probes and twelve model-guided probes.'),
        figure(root/'figures'/'bo_progress.png',maxheight=210,
               caption='Figure 4. Required Bayesian optimizer progress: validation F1 per probe and best-so-far.'),
        tab([['Bayesian optimization','Result'],
             ['Total evaluations',str(bo['total_probes']) if bo else 'NOT RUN'],
             ['Distinct decoded configurations',str(bo['unique_configs']) if bo else 'NOT RUN'],
             ['Selected B / activation',(str(bo['B'])+' / '+bo['activation']) if bo else 'NOT RUN'],
             ['Best observed validation macro-F1',f"{bo['fitness']:.4f}" if bo else 'NOT RUN']],[297,171]),
        P('The raw progress log records original continuous proposals, decoded choices, F1, best epoch and whether training was cached. The chosen BO configuration is the best actually <b>evaluated decoded</b> candidate, never a rounded value from the optimizer\'s GP prediction alone.'))
    nextpage()
    # 6 BO final and comparison
    add(H('5. Bayesian optimization: selected final model'),
        figure(root/'figures'/'bo_final_train_f1.png',maxheight=218,
               caption='Figure 5. Required BO-selected model training macro-F1 versus epoch.'),
        tab([['BO final model','Value'],
            ['Activation',bo['activation'] if bo else 'Pending'],
            ['Mini-batch B',str(bo['B']) if bo else 'Pending'],
            ['Retraining epochs',str(bo['best_epoch']) if bo else 'Pending'],
            ['Held-out test macro-F1',f"{bo_result['test']['macro_f1']:.4f}" if bo_result else 'Pending'],
            ['Held-out test accuracy',f"{bo_result['test']['accuracy']:.4f}" if bo_result else 'Pending']],[292,176]),
        H('6. GA versus Bayesian optimization'),
        P('The GA uses an explicit evolutionary population, roulette, crossover, mutation and age-dependent turnover. It naturally accommodates discrete chromosomes and explores multiple areas in parallel, but may lose good solutions when they expire by age and can waste evaluations on duplicates.'),
        P('Bayesian optimization builds a surrogate of validation performance and uses an acquisition policy to choose new trials. It can be more sample-efficient when training models is expensive, but a Gaussian-process surrogate assumes a relatively smooth search space, while our activation choices are categorical and our batch sizes integer-valued. Rounding causes duplicated decoded trials.'),
        P(('Observed GA and BO configurations: '+str(ga['B'])+'/'+ga['activation']+' vs '+str(bo['B'])+'/'+bo['activation']+'. The held-out test F1 scores are '+f"{ga_result['test']['macro_f1']:.4f}"+' and '+f"{bo_result['test']['macro_f1']:.4f}"+'.' if ga and bo and ga_result and bo_result else 'Quantitative head-to-head comparison is pending the actual BO run. It would be misleading to infer the BO winner from a GA-only experiment.')))
    nextpage()
    # 7 diagnostics
    add(H('7. Nonstandard diagnostics for search behavior'),
        figure(root/'figures'/'ga_age_diversity_NONSTANDARD.png',maxheight=200,
               caption='Figure 6. Nonstandard: GA phenotypic diversity and mean population age across generations.'),
        figure(root/'figures'/'bo_decoded_landscape_NONSTANDARD.png',maxheight=186,
               caption='Figure 7. Nonstandard: Bayesian continuous proposals decoded into actual discrete choices.'),
        P('These diagnostics are not just standard loss or accuracy curves. GA diversity detects premature convergence or redundant mutations; age measures whether the mandated survivor rule really turns over the population. BO\'s decoded landscape checks categorical coverage, duplicate proposals and whether small batches dominate the budget.'),
        P('All fitness records come from the same seeded train/validation split and the same neural architecture. When BO is complete, the optional observed-best-versus-budget plot additionally compares search efficiency in numbers of black-box calls.'))
    nextpage()
    # 8 validation
    add(H('8. Quantitative correctness and controlled experiments'),
        P('Implementation checks alone are insufficient. These independent checks test the predicted behavior of learning and optimization under deliberate interventions.'),
        tab([['Controlled prediction / test','Actual measured outcome'],
            ['Custom macro-F1 matches sklearn',f"absolute error {val['f1_abs_error']:.2g}" if val else 'Pending'],
            ['Majority guess: accuracy vs macro-F1',f"{val['majority_accuracy']:.3f} vs {val['majority_macro_f1']:.3f}" if val else 'Pending'],
            ['Roulette weights vs draw frequencies',f"max error {val['roulette_max_abs_probability_error']:.4f}" if val else 'Pending'],
            ['One-point inheritance for all 11 cut positions','PASS' if val and val['crossover_inheritance_pass'] else 'Pending'],
            ['Synthetic benchmark: GA / BO',((f"GA={val['synthetic_ga_best_last_f1']:.4f}, " if val else 'GA pending, ')+(f"BO={bo_check['best_fitness']:.4f}" if bo_check else 'BO pending'))],
            ['GA synthetic final activation',val['synthetic_ga_best_activation'] if val else 'Pending'],
            ['Real vs deliberately shuffled training labels',f"{val['real_label_signal_val_f1']:.3f} vs {val['shuffled_label_control_val_f1']:.3f}" if val else 'Pending'],
            ['Repeated seed: validation histories match','exact' if val and val['repeated_seed_exact_fitness'] else 'Pending'],
            ['Tiny vs big B: minibatches per epoch',f"{val['steps_per_epoch_B16']} vs {val['steps_per_epoch_B1024']}" if val else 'Pending']],[277,191]),
        P('A large true-label versus shuffled-label F1 gap is evidence that the network learns digit information, not a data-format artifact. The synthetic roulette and one-point tests compare measured behavior with analytical predictions. A seeded repetition validates stochastic reproducibility.'),
        P('Search implementation and data-path tests are executable with pytest. The more expensive interventions above are rerunnable using <font name="Courier">python validate.py</font>; results are recorded in runs/validation.json.'))
    nextpage()
    # 9 edge cases / extension
    add(H('9. Edge cases, limitations and three-month validation plan'),
        P('<b>Edge cases.</b> Boundary mini-batches B=16 and B=1024; a final short batch; categorical ties; three activation choices represented by four binary codes; zero-fitness roulette weights; two distinct chromosome parents; no crossover at chromosome endpoints; mutation at rates 0 and 1; premature genetic aging; duplicate search proposals; early-stopping plateaus; a candidate hitting max epochs; class imbalance and absent predictions; nonfinite pixels/labels; missing or mismatched test arrays; stale search cache after changing datasets; and test leakage. They are explicitly checked, repaired or rejected.'),
        P('<b>Results caveats.</b> A fixed random seed is convenient for fair comparisons but understates generalization across training randomness. Search budget is finite, and multiple hyperparameter trials can overfit the validation split. SGD epochs are not equal-compute budgets for different B. Test data were reserved until final selected-model evaluation.'),
        H('Additional three-month study'),
        P('1. Repeat GA and BO across 10-20 independent train/split/search seeds, with confidence intervals on macro-F1 and paired comparisons at equal numbers of unique evaluated configurations.'),
        P('2. Use matched SGD-update budgets versus matched epoch budgets to separate training compute from genuine batch-size effects. Measure GPU/CPU time and energy.'),
        P('3. Compare BO surrogate choices: discrete categorical kernels, log-scaled B, one-hot activation embeddings and duplicate-aware acquisition, with held-out analytic test functions of known optima.'),
        P('4. Ablate roulette scaling, mutation rate, crossover probability, population age cap and elitism; quantify diversity and recovery after population collapse.'),
        P('5. Investigate early-stopping sensitivity, learning-rate interaction, bootstrap uncertainty across digit classes and the effect of writer-held-out (instead of image-level) validation.'),
        P('<b>Sources.</b> Assignment 4 - AutoML; supplied Federated EMNIST; Caldas et al. (2018), LEAF; bayesian-optimization package: https://github.com/bayesian-optimization/BayesianOptimization.'),
        P('Code and logs are included in the repository; private course data are excluded.'))
    doc.build(st,onFirstPage=footer,onLaterPages=footer)
    from pypdf import PdfReader
    count=len(PdfReader(outfile).pages)
    print(f'Created {outfile}: {count} pages, final={final}, official_data={official}, bo_complete={bool(bo)}')
    if count>10:
        raise RuntimeError(f'PDF EXCEEDS ASSIGNMENT 10-PAGE LIMIT: {count}. Do not submit.')
    if count<8:
        print('Notice: fewer than 8 pages; visually review report layout')
    return outfile

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='private_data');ap.add_argument('--runs',default='runs')
    ap.add_argument('--username',default='Eddiesg666');ap.add_argument('--repo',default='IEMS469-Assignment4')
    ap.add_argument('--final',action='store_true');ap.add_argument('--allow-derived',action='store_true')
    ap.add_argument('--out',default=None)
    a=ap.parse_args();generate(a.data,a.runs,a.username,a.repo,a.final,a.allow_derived,a.out)
