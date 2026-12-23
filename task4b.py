'''
Code adapted from and methods learned through the CSC3431 (Engineering Biology and AI)
lecture slides and practical materials by Jichun Li, Newcastle University 2026.

Labware, deck slots, pipette and 4 liquid handling sections follow
Opentrons Protocol API tutorial (https://docs.opentrons.com/python-api/tutorial/). 
'''

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sb

# Make folders if they don't exist
os.makedirs('processed', exist_ok=True)
os.makedirs('results', exist_ok=True)

CANDIDATE_PATH = 'processed/task4_candidates.csv'
PROTOCOL_PATH = 'results/task4b-protocol.py'

REPLICATES = 3      # wells per candidate
VOLUME = 90         # master mix per well in microlitres
CONTROLS = 3        # no-template control wells

MIN_VOLUME = 5
MAX_VOLUME = 200
WELL_CAPACITY = 360
SOURCE_VOLUME = 2000

sb.set_style('whitegrid')
sb.set_context('paper')
sb.set_palette('deep', color_codes=True)

PROTOCOL_TEMPLATE = '''from opentrons import protocol_api

# Opentrons Flex protocol generated for TEACHING and OFFLINE SIMULATION.
# Verify labware, mounts, tip compatibility and API support before hardware use.
requirements = {"robotType": "Flex", "apiLevel": "2.30"}
metadata = {"protocolName": "Generated protein candidate expression screen"}

# One transfer per row: source reservoir well, destination plate well, volume in microlitres.
TRANSFERS = __TRANSFERS__


def run(protocol: protocol_api.ProtocolContext):
    # Deck positions identify where the labware is located.
    plate = protocol.load_labware("corning_96_wellplate_360ul_flat", "D1")
    reservoir = protocol.load_labware("nest_12_reservoir_15ml", "D3")
    tips = protocol.load_labware("opentrons_flex_96_tiprack_200ul", "D2")
    pipette = protocol.load_instrument(
        "flex_1channel_1000", "left", tip_racks=[tips]
    )
    protocol.load_trash_bin("A3")

    protocol.comment("Starting candidate expression screen")
    for source, destination, volume in TRANSFERS:
        pipette.pick_up_tip()  # Attach a disposable tip.
        pipette.aspirate(volume, reservoir[source])  # Draw liquid from source.
        pipette.dispense(volume, plate[destination])  # Deliver liquid to target well.
        pipette.drop_tip()  # Discard the used tip.
        protocol.comment("Dispensed " + str(volume) + " uL from " + source + " into " + destination)
    protocol.comment("Candidate expression screen finished")
'''

# Get candidates from task4a.py
def get_candidates():
    if os.path.exists(CANDIDATE_PATH):
        return pd.read_csv(CANDIDATE_PATH)
    print('Candidates not found please run task4a.py and try again. ')
    sys.exit()

# Set out plate with a row per candidate and a row of controls
# Master mix (reservoir A1) into candidate wells - buffer only (reservoir A2) into controls
def build_well_map(candidates):
    rows = []
    for r, candidate in enumerate(candidates['candidate']):
        for replicate in range(REPLICATES):
            rows.append(dict(well=f'{chr(65 + r)}{replicate + 1}', content=candidate,
                             source='A1', volume=VOLUME, replicate=replicate + 1))
    for replicate in range(CONTROLS):
        rows.append(dict(well=f'{chr(65 + len(candidates))}{replicate + 1}', content='Control',
                         source='A2', volume=VOLUME, replicate=replicate + 1))
    return pd.DataFrame(rows)

# Check for teaching setup (not substitute for hardware validation)
def check_well_map(well_map):
    if not (MIN_VOLUME <= VOLUME <= MAX_VOLUME):
        raise ValueError(f'Volume must be between {MIN_VOLUME} and {MAX_VOLUME} uL.')
    if well_map['well'].duplicated().any():
        raise ValueError('Each well can only be used once.')
    if well_map.groupby('well')['volume'].sum().max() > WELL_CAPACITY:
        raise ValueError(f'Wells hold at most {WELL_CAPACITY} uL.')
    used = well_map.groupby('source')['volume'].sum()
    if used.max() > SOURCE_VOLUME:
        raise ValueError(f'Not enough liquid: source wells hold {SOURCE_VOLUME} uL.')
    return used

# Write protocol file for the Opentrons App
def write_protocol(well_map):
    transfers = [(row['source'], row['well'], int(row['volume'])) for _, row in well_map.iterrows()]
    text = ',\n    '.join(str(transfer) for transfer in transfers)
    protocol = PROTOCOL_TEMPLATE.replace('__TRANSFERS__', '[\n    ' + text + ',\n]')
    with open(PROTOCOL_PATH, 'w', encoding='utf-8') as file:
        file.write(protocol)
    return protocol

# Plot plate showing which wells are filled
def plot_plate(well_map):
    contents = sorted(well_map['content'].unique())
    colours = dict(zip(contents, sb.color_palette('deep', len(contents))))
    filled = dict(zip(well_map['well'], well_map['content']))

    fig, p = plt.subplots(figsize=(10, 6))
    for r in range(8):
        for c in range(12):
            well = f'{chr(65 + r)}{c + 1}'
            content = filled.get(well)
            p.scatter(c + 1, 8 - r, s=320, color=colours.get(content, '#e7eef6'),
                      edgecolor='#9cb1c7', zorder=2)
    for content, colour in colours.items():
        p.scatter([], [], s=100, color=colour, label=content)

    p.set(xlim=(0.3, 12.7), ylim=(0.3, 8.7), xticks=range(1, 13), yticks=range(1, 9),
          title=f'Plate layout ({VOLUME} uL per well)')
    p.set_yticklabels([chr(72 - i) for i in range(8)])
    p.legend(title='Well contents', bbox_to_anchor=(1, 1), loc='upper left')
    plt.tight_layout()
    fig.savefig('results/task4b-fig1.png', dpi=300, bbox_inches='tight')
    plt.show()

candidates = get_candidates()
print('Candidates to plate out: ')
print(candidates[['candidate', 'experiment', 'temperature', 'length', 'score']].to_string(index=False))

# Build and check plate layout
well_map = build_well_map(candidates)
used = check_well_map(well_map)

print(well_map.to_string(index=False))
well_map.to_csv('results/task4b-table1.csv', index=False)

print('Wells filled:', len(well_map))
print('Tips used (fresh tip per transfer):', len(well_map))
for source, volume in used.items():
    print(f'Reservoir {source}: {volume} uL used, {SOURCE_VOLUME - volume} uL left')

plot_plate(well_map)

# Write protocol and print it
protocol = write_protocol(well_map)
print('Protocol written to', PROTOCOL_PATH)
print(protocol)

# Check protocol with the Opentrons simulator if its installed
try:
    from opentrons.simulate import simulate, format_runlog
    print('Simulating protocol, please wait...')
    with open(PROTOCOL_PATH, encoding='utf-8') as file:
        runlog, _ = simulate(file)
    print(format_runlog(runlog))
    print('Protocol simulated successfully.')
except ImportError:
    print('Opentrons package not installed - import the protocol into the Opentrons App to check it.')
