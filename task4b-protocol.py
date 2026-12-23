from opentrons import protocol_api

# Opentrons Flex protocol generated for TEACHING and OFFLINE SIMULATION.
# Verify labware, mounts, tip compatibility and API support before hardware use.
requirements = {"robotType": "Flex", "apiLevel": "2.30"}
metadata = {"protocolName": "Generated protein candidate expression screen"}

# One transfer per row: source reservoir well, destination plate well, volume in microlitres.
TRANSFERS = [
    ('A1', 'A1', 90),
    ('A1', 'A2', 90),
    ('A1', 'A3', 90),
    ('A1', 'B1', 90),
    ('A1', 'B2', 90),
    ('A1', 'B3', 90),
    ('A1', 'C1', 90),
    ('A1', 'C2', 90),
    ('A1', 'C3', 90),
    ('A2', 'D1', 90),
    ('A2', 'D2', 90),
    ('A2', 'D3', 90),
]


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
