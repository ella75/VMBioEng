'''
Code adapted from and methods learned through the CSC3431 (Engineering Biology and AI)
lecture slides and practical materials by Jichun Li, Newcastle University 2026.

Code has also been adapted from my CSC3432 Coursework code, which adapts code and
uses learned methods from CSC3432 (Biomedical Data Analytics and AI) lecture slides and
practical materials by Dr Pawel Widera and Jaume Bacardit, Newcastle University 2026.
'''

import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb
import torch

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from transformers import AutoModelForCausalLM, AutoTokenizer

# Make folders if they don't exist
os.makedirs('processed', exist_ok=True)
os.makedirs('results', exist_ok=True)

PICKLE_PATH = 'processed/task4_sequences.pkl'
CANDIDATE_PATH = 'processed/task4_candidates.csv'
MODEL_ID = 'AI4PD/ProtGPT3-112M-dpo'

SEED = 127  # Need for reproducibility
RUNS = 3    # Repeats of each configuration (one sequence is weak evidence)
CANDIDATES = 3

sb.set_style('whitegrid')
sb.set_context('paper')
sb.set_palette('deep', color_codes=True)

# Set configurations to compare (one change at a time from middle setting)
configs = [
    dict(name='Low temperature', prefix='MKT', temperature=0.4, top_p=0.9, max_new_tokens=100),
    dict(name='Mid temperature', prefix='MKT', temperature=0.8, top_p=0.9, max_new_tokens=100),
    dict(name='High temperature', prefix='MKT', temperature=1.2, top_p=0.9, max_new_tokens=100),
]

CANONICAL_AA = set('ACDEFGHIKLMNPQRSTVWY')

'''
The following 2 functions are blocks of code taken from the Topic 8 Practical 2 notebook:
Section 2 - Generate your first protein
Author: Jichun Li, Newcastle University 2026
Access date: 22.12.26
I have adapted the code by making the generation settings arguments so the 
experiment can loop through them. 
'''

# Keep the 20 standard amino acids (drops direction token and anything else)
def clean_protein_sequence(text):
    text = text.upper()
    return ''.join(ch for ch in text if ch in CANONICAL_AA)

# Generate one sequence from a prefix (1 = generate N-terminus to C-terminus)
def generate_protein(prefix='MKT', temperature=0.8, top_p=0.9, max_new_tokens=100, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    prompt = '1' + prefix.upper().strip()
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.bos_token_id,
        )

    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return clean_protein_sequence(decoded)

# Get sequence properties from Biopython
def protein_properties(sequence):
    sequence = clean_protein_sequence(sequence)
    if len(sequence) < 2:
        raise ValueError('Sequence is too short to analyse.')

    analysis = ProteinAnalysis(sequence)
    return {
        'sequence': sequence,
        'length': len(sequence),
        'molecular_weight': analysis.molecular_weight(),
        'pI': analysis.isoelectric_point(),
        'GRAVY': analysis.gravy(),
        'aromaticity': analysis.aromaticity(),
        'instability_index': analysis.instability_index(),
    }

# Get proportion of each amino acid in a sequence
def amino_acid_composition(sequence):
    sequence = clean_protein_sequence(sequence)
    return {aa: sequence.count(aa) / len(sequence) for aa in sorted(CANONICAL_AA)}

# Find longest run of the same amino acid (long runs are low-complexity, not protein like)
def longest_repeat(sequence):
    longest, run = 1, 1
    for i in range(1, len(sequence)):
        run = run + 1 if sequence[i] == sequence[i - 1] else 1
        longest = max(longest, run)
    return longest

# Score candidates on how soluble, stable and complex they are
# Each property scaled 0-1 then averaged so no property takes over
def candidate_score(row):
    soluble = 1 - min(abs(row['GRAVY']) / 1.5, 1)              # GRAVY near 0
    stable = 1 - min(row['instability_index'] / 80, 1)          # Lower instability index
    complexity = 1 - min((row['longest_repeat'] - 1) / 6, 1)    # Shorter repeats
    return round(np.mean([soluble, stable, complexity]), 3)

# Get pickle if there is one (to save processing time)
def get_generated_data():
    if os.path.exists(PICKLE_PATH):
        return pd.read_pickle(PICKLE_PATH)

    print('Generating sequences, please wait...')
    rows = []
    for config in configs:
        for run in range(RUNS):
            sequence = generate_protein(
                prefix=config['prefix'],
                temperature=config['temperature'],
                top_p=config['top_p'],
                max_new_tokens=config['max_new_tokens'],
                seed=1000 + run)

            row = protein_properties(sequence)
            row.update({
                'experiment': config['name'],
                'run': run + 1,
                'prefix': config['prefix'],
                'temperature': config['temperature'],
                'top_p': config['top_p'],
                'seed': 1000 + run,
                'longest_repeat': longest_repeat(row['sequence'])})
            rows.append(row)
        print(f'{config["name"]} finished, please wait...')

    generated = pd.DataFrame(rows)
    generated.to_pickle(PICKLE_PATH)
    return generated

# Load tokenizer and model (float16 if GPU available)
print('Loading model, please wait...')
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID, trust_remote_code=True, add_bos_token=True, add_eos_token=False, padding_side='left')

dtype = torch.float16 if torch.cuda.is_available() else torch.float32
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=dtype, device_map='auto', trust_remote_code=True)
model.eval()

print('CUDA available:', torch.cuda.is_available())
print('Model loaded:', MODEL_ID)

generated = get_generated_data()

# Score and rank each sequence
generated['score'] = generated.apply(candidate_score, axis=1)
generated = generated.sort_values('score', ascending=False).reset_index(drop=True)
generated['candidate'] = ['C' + str(i + 1) for i in range(len(generated))]

# Build table of all sequences and save to results
columns = ['candidate', 'experiment', 'run', 'temperature', 'length', 'molecular_weight',
           'pI', 'GRAVY', 'aromaticity', 'instability_index', 'longest_repeat', 'score']
print(generated[columns].round(3).to_string(index=False))
generated.round(3).to_csv('results/task4a-table1.csv', index=False)

# Compare and build table of results of each configuration
# Standard deviation shows spread across the repeats
summary = (generated
           .groupby('experiment')[['length', 'molecular_weight', 'pI', 'GRAVY', 'instability_index', 'score']]
           .agg(['mean', 'std']).round(3))
print(summary.to_string())
summary.to_csv('results/task4a-table2.csv')

# Plot, save and show boxplots of properties for each configuration
properties = ['length', 'pI', 'GRAVY', 'instability_index']
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, prop in zip(axes, properties):
    sb.boxplot(data=generated, x='experiment', y=prop, ax=ax, color='lightblue')
    sb.stripplot(data=generated, x='experiment', y=prop, ax=ax, color='black', size=4)
    ax.set(title=f'{prop} by configuration', xlabel='')
    ax.tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig('results/task4a-fig1.png', dpi=300, bbox_inches='tight')
plt.show()

# Take top scoring sequences as the candidates to plate out
candidates = generated.head(CANDIDATES).copy()
print('Candidates chosen for the plate:')
print(candidates[['candidate', 'experiment', 'temperature', 'length', 'GRAVY',
                  'instability_index', 'score']].round(3).to_string(index=False))

# Plot, save and show amino acid composition of each candidate
composition = pd.DataFrame({row['candidate']: amino_acid_composition(row['sequence'])
                            for _, row in candidates.iterrows()})
ax = composition.plot(kind='bar', figsize=(11, 4), width=0.8)
ax.set(xlabel='Amino acid', ylabel='Fraction of sequence',
       title='Amino acid composition of the chosen candidates')
ax.legend(title='Candidate')
plt.tight_layout()
plt.savefig('results/task4a-fig2.png', dpi=300, bbox_inches='tight')
plt.show()

# Save candidates for liquid handling script
candidates[['candidate', 'experiment', 'temperature', 'length', 'molecular_weight',
            'pI', 'GRAVY', 'instability_index', 'score', 'sequence']].round(3).to_csv(CANDIDATE_PATH, index=False)
print('Candidates saved to', CANDIDATE_PATH)
print('Generated sequences are not known to fold, be stable or have any function.')
