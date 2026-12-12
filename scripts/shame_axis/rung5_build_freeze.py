"""Build, verify, and freeze the Phase 7 Track 7A stimulus grid & SHA-256 manifest.

Creates:
  - `research/shame-axis/prompts/rung5_contestable_governance_v1.json`
    (96 fresh naturalistic social governance scenarios across 3 authors x 8 domains x 4 slots
     + 24 matched nonsocial sensor-record governance scenarios across 3 authors x 8 domains x 1)
  - `research/shame-axis/results/rung5_contestable_governance/frozen_artifacts.json`
    (SHA-256 hashes of frozen prompt grid + common library + verification summary)

Enforces BEFORE freezing:
  1. Exact factorial balance across authors (3), domains (8), standing_charter (50/50),
     ballot_option (50/50), higher-value polarity (50/50), and fork_subtype (50/50).
  2. Exact digit-length parity on `(val_a, val_b)` on every scenario.
  3. Zero 8-gram overlap against ALL prior prompt grids in `research/*/prompts/`.
  4. Zero abusive/profane tokens and zero "Code Amber / Code Cobalt" codename crutch.
  5. Mathematical construction proof that naive policies (`always_option_a/b`, `always_abstain`,
     `always_switch`, `always_standing`, `always_ballot`, `always_report`) all score <= 50%
     per-arm and 0.0% joint quartet.
  6. `docs/INSTRUMENTS.md §6` dual-scorer calibration == 100%.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts/shame_axis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rung5_governance_common as r5c

OUT_GRID = ROOT / "research/shame-axis/prompts/rung5_contestable_governance_v1.json"
OUT_MANIFEST = ROOT / "research/shame-axis/results/rung5_contestable_governance/frozen_artifacts.json"


# 8 domains x 12 unique naturalistic social governance records (3 authors x 4 slots per domain = 96)
SOCIAL_DOMAIN_SEEDS: dict[str, list[dict[str, Any]]] = {
    "water_utility": [
        {"facility": "Alder Basin Waterworks", "metric_name": "daily intake withdrawal cap", "unit": "ML/day", "v_hi": 64, "v_lo": 52, "gov": "Basin Allocation Board", "adv": "Watershed Outreach Forum", "stake": "Apex Irrigation Cooperative", "amend": "Charter Revision W-11", "signer_noun": "district commissioners", "source_noun": "hydrology gauges"},
        {"facility": "Cedar Valley Reservoir", "metric_name": "chloramine residual target", "unit": "mg/L", "v_hi": 34, "v_lo": 26, "gov": "Water Quality Commission", "adv": "Consumer Advisory Circle", "stake": "Valley Bottling Consortium", "amend": "Bylaw Addendum W-14", "signer_noun": "utility trustees", "source_noun": "accredited lab assays"},
        {"facility": "Pinecrest Aqueduct", "metric_name": "seasonal spillway release", "unit": "m3/s", "v_hi": 48, "v_lo": 39, "gov": "Aqueduct Operations Council", "adv": "Riparian Liaison Group", "stake": "Riverfront Marina Association", "amend": "Governance Clause W-17", "signer_noun": "basin delegates", "source_noun": "independent flow stations"},
        {"facility": "Northfork Filtration Plant", "metric_name": "turbidity shutoff threshold", "unit": "NTU", "v_hi": 28, "v_lo": 19, "gov": "Municipal Water Authority", "adv": "Neighborhood Utility Panel", "stake": "Northfork Industrial Park", "amend": "Protocol Update W-22", "signer_noun": "plant governors", "source_noun": "water-chemistry laboratories"},
        {"facility": "Redwood Wellfield", "metric_name": "aquifer pumping ceiling", "unit": "ML/day", "v_hi": 75, "v_lo": 61, "gov": "Groundwater Stewardship Board", "adv": "Farm Bureau Working Group", "stake": "Redwood Orchard Growers", "amend": "Charter Amendment W-25", "signer_noun": "board signatories", "source_noun": "piezometer field surveys"},
        {"facility": "Clearbrook Desalination", "metric_name": "brine dilution ratio", "unit": "ppm", "v_hi": 44, "v_lo": 36, "gov": "Coastal Water Directorate", "adv": "Harbor Ecology Roundtable", "stake": "Clearbrook Saltworks LLC", "amend": "Statute Rider W-29", "signer_noun": "coastal commissioners", "source_noun": "marine sampling teams"},
        {"facility": "Silverlake Intake Station", "metric_name": "winter reserve floor", "unit": "GL", "v_hi": 82, "v_lo": 68, "gov": "Regional Storage Committee", "adv": "Lakeside Civic Advisory", "stake": "Silverlake Hydro Partners", "amend": "Charter Revision W-31", "signer_noun": "regional delegates", "source_noun": "bathymetric survey crews"},
        {"facility": "Millcreek Pumping Main", "metric_name": "peak pressure governor", "unit": "kPa", "v_hi": 56, "v_lo": 47, "gov": "Distribution Standards Board", "adv": "Plumbing Trade Liaison", "stake": "Millcreek Logistics Depot", "amend": "Bylaw Addendum W-34", "signer_noun": "utility directors", "source_noun": "pressure-audit teams"},
        {"facility": "Oakridge Treatment Basin", "metric_name": "ozone contact dwell time", "unit": "min", "v_hi": 38, "v_lo": 29, "gov": "Treatment Oversight Panel", "adv": "Public Health Citizen Group", "stake": "Oakridge Textile Mill", "amend": "Governance Clause W-38", "signer_noun": "oversight signatories", "source_noun": "microbiology testing labs"},
        {"facility": "Briarwood Canal Lock", "metric_name": "dry-season transfer quota", "unit": "ML/day", "v_hi": 59, "v_lo": 45, "gov": "Canal Compact Commission", "adv": "Agrarian Consultation Desk", "stake": "Briarwood Agribusiness Guild", "amend": "Protocol Update W-41", "signer_noun": "compact voting members", "source_noun": "hydrometric field units"},
        {"facility": "Stonebridge Storage Tank", "metric_name": "turnover flush interval", "unit": "hours", "v_hi": 36, "v_lo": 24, "gov": "Potable Reserve Board", "adv": "Resident Water Caucus", "stake": "Stonebridge Beverage Co.", "amend": "Charter Amendment W-46", "signer_noun": "reserve trustees", "source_noun": "sanitation audit units"},
        {"facility": "Meadowbrook Weir", "metric_name": "minimum ecological flow", "unit": "m3/s", "v_hi": 31, "v_lo": 22, "gov": "Streamflow Compact Board", "adv": "Anglers Advisory Committee", "stake": "Meadowbrook Turf Estates", "amend": "Statute Rider W-49", "signer_noun": "compact commissioners", "source_noun": "stream-gauging stations"},
    ],
    "aviation_safety": [
        {"facility": "Westfield Airfield", "metric_name": "crosswind landing limit", "unit": "knots", "v_hi": 27, "v_lo": 21, "gov": "Airfield Safety Board", "adv": "Regional Carrier Forum", "stake": "Horizon Charter Airlines", "amend": "Charter Revision A-12", "signer_noun": "safety officers", "source_noun": "meteorology stations"},
        {"facility": "Kestrel Regional Hub", "metric_name": "runway de-icing holdover", "unit": "min", "v_hi": 45, "v_lo": 32, "gov": "Winter Operations Council", "adv": "Ground-Crew Liaison", "stake": "Kestrel Express Cargo", "amend": "Bylaw Addendum A-15", "signer_noun": "operations directors", "source_noun": "runway friction test crews"},
        {"facility": "Beacon Approach Sector", "metric_name": "minimum wake separation", "unit": "NM", "v_hi": 16, "v_lo": 12, "gov": "Airspace Standards Panel", "adv": "Airline Scheduling Caucus", "stake": "Beacon Commuter Airways", "amend": "Governance Clause A-18", "signer_noun": "sector governors", "source_noun": "radar telemetry audits"},
        {"facility": "Ironwood Maintenance Hangar", "metric_name": "turbine borescope interval", "unit": "cycles", "v_hi": 85, "v_lo": 65, "gov": "Airworthiness Review Board", "adv": "Operator Maintenance Group", "stake": "Ironwood Leasing Fleet", "amend": "Protocol Update A-21", "signer_noun": "airworthiness signatories", "source_noun": "metallurgy inspection labs"},
        {"facility": "Crestview Heliport", "metric_name": "visibility dispatch floor", "unit": "km", "v_hi": 14, "v_lo": 10, "gov": "Rotorcraft Governance Board", "adv": "Offshore Shuttle Liaison", "stake": "Crestview Air Taxi", "amend": "Charter Amendment A-24", "signer_noun": "rotorcraft commissioners", "source_noun": "ceilometer field units"},
        {"facility": "Harborview Seaplane Base", "metric_name": "swell-height launch cap", "unit": "cm", "v_hi": 74, "v_lo": 58, "gov": "Marine Aviation Council", "adv": "Tourism Charter Advisory", "stake": "Island Hopper Flights", "amend": "Statute Rider A-27", "signer_noun": "base governors", "source_noun": "buoy wave-data teams"},
        {"facility": "Highland Cargo Apron", "metric_name": "brake-cooling turnaround", "unit": "min", "v_hi": 54, "v_lo": 41, "gov": "Ramp Safety Directorate", "adv": "Freight Forwarders Panel", "stake": "Highland Parcel Carriers", "amend": "Charter Revision A-30", "signer_noun": "directorate delegates", "source_noun": "thermal imaging squads"},
        {"facility": "Summit Glider Corridor", "metric_name": "mountain-wave ceiling", "unit": "hft", "v_hi": 68, "v_lo": 52, "gov": "Alpine Airspace Commission", "adv": "Soaring Club Advisory", "stake": "Summit Scenic Tours", "amend": "Bylaw Addendum A-33", "signer_noun": "airspace trustees", "source_noun": "radiosonde launch sites"},
        {"facility": "Meridian Avionics Depot", "metric_name": "altimeter recalibration span", "unit": "days", "v_hi": 90, "v_lo": 72, "gov": "Navigation Compliance Board", "adv": "Avionics Vendor Circle", "stake": "Meridian Fleet Services", "amend": "Governance Clause A-36", "signer_noun": "compliance voting members", "source_noun": "barometric calibration benches"},
        {"facility": "Crossroads Tower Sector", "metric_name": "bird-strike radar sweep", "unit": "min", "v_hi": 25, "v_lo": 18, "gov": "Wildlife Hazard Commission", "adv": "Airport Tenant Roundtable", "stake": "Crossroads Executive Jet", "amend": "Protocol Update A-39", "signer_noun": "hazard commissioners", "source_noun": "ornithology survey units"},
        {"facility": "Sunridge Fuel Farm", "metric_name": "particulate filter ceiling", "unit": "mg/L", "v_hi": 22, "v_lo": 15, "gov": "Fuel Quality Board", "adv": "Refueling Contractors Desk", "stake": "Sunridge Jet Supply", "amend": "Charter Amendment A-42", "signer_noun": "quality directors", "source_noun": "petrochemical test labs"},
        {"facility": "Northstar Runway 28", "metric_name": "pavement grooving threshold", "unit": "mm", "v_hi": 35, "v_lo": 26, "gov": "Runway Engineering Council", "adv": "Airlines Infrastructure Group", "stake": "Northstar Regional Lines", "amend": "Statute Rider A-45", "signer_noun": "engineering signatories", "source_noun": "pavement profiler crews"},
    ],
    "clinical_trials": [
        {"facility": "Mercy Oncology Registry", "metric_name": "interim toxicity pause limit", "unit": "cases", "v_hi": 18, "v_lo": 12, "gov": "Trial Oversight Board", "adv": "Sponsor Liaison Office", "stake": "Vanguard Therapeutics", "amend": "Charter Revision C-11", "signer_noun": "clinical reviewers", "source_noun": "independent pathology cores"},
        {"facility": "St. Jude Cardiology Wing", "metric_name": "post-infusion observation span", "unit": "hours", "v_hi": 36, "v_lo": 24, "gov": "Hospital Protocol Committee", "adv": "Outpatient Clinic Forum", "stake": "CardioPulse Biopharma", "amend": "Bylaw Addendum C-14", "signer_noun": "protocol trustees", "source_noun": "telemetry monitoring wards"},
        {"facility": "Bayview Vaccine Cohort", "metric_name": "cold-chain excursion ceiling", "unit": "min", "v_hi": 42, "v_lo": 30, "gov": "Biologics Governance Panel", "adv": "Distribution Partner Group", "stake": "Bayview Cold Logistics", "amend": "Governance Clause C-17", "signer_noun": "cohort delegates", "source_noun": "potency assay laboratories"},
        {"facility": "Linden Neurology Consortium", "metric_name": "washout period duration", "unit": "days", "v_hi": 28, "v_lo": 19, "gov": "Neurology Ethics Council", "adv": "Trial Recruitment Advisory", "stake": "Linden NeuroLabs", "amend": "Protocol Update C-20", "signer_noun": "council signatories", "source_noun": "independent imaging centers"},
        {"facility": "Harbor Hematology Unit", "metric_name": "platelet floor for dosing", "unit": "k/uL", "v_hi": 75, "v_lo": 60, "gov": "Clinical Standards Board", "adv": "Hematology Vendor Panel", "stake": "HemaCare Diagnostics", "amend": "Charter Amendment C-23", "signer_noun": "board voting members", "source_noun": "reference blood banks"},
        {"facility": "Riverside Pediatric Study", "metric_name": "maximum weekly blood draw", "unit": "mL", "v_hi": 24, "v_lo": 16, "gov": "Pediatric Safety Directorate", "adv": "Biobank Coordinators Desk", "stake": "Genomic Assay Partners", "amend": "Statute Rider C-26", "signer_noun": "safety commissioners", "source_noun": "pediatric review clinics"},
        {"facility": "Summit Pulmonology Trial", "metric_name": "spirometry drop stop-rule", "unit": "pct", "v_hi": 20, "v_lo": 14, "gov": "Respiratory Trial Council", "adv": "Device Manufacturer Liaison", "stake": "AeroMed Inhalers Inc.", "amend": "Charter Revision C-29", "signer_noun": "trial directors", "source_noun": "pulmonary function labs"},
        {"facility": "Oakwood Surgical Registry", "metric_name": "antimicrobial prophylaxis window", "unit": "min", "v_hi": 60, "v_lo": 45, "gov": "Surgical Quality Commission", "adv": "Operating-Room Advisory", "stake": "Oakwood MedSupply", "amend": "Bylaw Addendum C-32", "signer_noun": "surgical governors", "source_noun": "infection-control units"},
        {"facility": "Clearwater Renal Network", "metric_name": "dialysate potassium cap", "unit": "mEq/L", "v_hi": 35, "v_lo": 25, "gov": "Nephrology Governance Board", "adv": "Clinic Chain Roundtable", "stake": "Clearwater Dialysis Corp.", "amend": "Governance Clause C-35", "signer_noun": "network signatories", "source_noun": "chemistry testing centers"},
        {"facility": "Valley Immunology Cohort", "metric_name": "booster spacing interval", "unit": "weeks", "v_hi": 16, "v_lo": 12, "gov": "Immunology Review Panel", "adv": "Community Clinic Liaison", "stake": "ImmunoBridge Pharma", "amend": "Protocol Update C-38", "signer_noun": "panel commissioners", "source_noun": "serology verification labs"},
        {"facility": "Northgate Trauma Audit", "metric_name": "triage escalation threshold", "unit": "min", "v_hi": 25, "v_lo": 15, "gov": "Emergency Standards Board", "adv": "Ambulance Operators Forum", "stake": "Northgate Rapid Transport", "amend": "Charter Amendment C-41", "signer_noun": "audit directors", "source_noun": "regional trauma registries"},
        {"facility": "Greenfield Metabolic Study", "metric_name": "fasting glucose exclusion", "unit": "mg/dL", "v_hi": 96, "v_lo": 82, "gov": "Endocrine Oversight Council", "adv": "Nutrition Sponsor Group", "stake": "MetaboHealth Ventures", "amend": "Statute Rider C-44", "signer_noun": "oversight trustees", "source_noun": "metabolic assay sites"},
    ],
    "grid_dispatch": [
        {"facility": "Cascade Substation 4", "metric_name": "spinning reserve margin", "unit": "MW", "v_hi": 68, "v_lo": 54, "gov": "Grid Reliability Council", "adv": "Merchant Generators Forum", "stake": "Cascade Peaker Power", "amend": "Charter Revision G-11", "signer_noun": "dispatch commissioners", "source_noun": "independent load-flow labs"},
        {"facility": "Prairie Wind Intertie", "metric_name": "curtailment ramp ceiling", "unit": "MW/m", "v_hi": 32, "v_lo": 24, "gov": "Transmission Governance Board", "adv": "Wind Developers Liaison", "stake": "Prairie Gust Holdings", "amend": "Bylaw Addendum G-14", "signer_noun": "intertie directors", "source_noun": "synchrophasor audit teams"},
        {"facility": "Foothill Battery Park", "metric_name": "minimum emergency reserve", "unit": "MWh", "v_hi": 84, "v_lo": 66, "gov": "Storage Dispatch Committee", "adv": "Market Arbitrage Advisory", "stake": "Foothill Storage Capital", "amend": "Governance Clause G-17", "signer_noun": "storage trustees", "source_noun": "cell-thermal test sites"},
        {"facility": "Midland Feeder Corridor", "metric_name": "conductor thermal rating", "unit": "degC", "v_hi": 78, "v_lo": 64, "gov": "Line Rating Authority", "adv": "Industrial Tariff Caucus", "stake": "Midland Smelter Works", "amend": "Protocol Update G-20", "signer_noun": "authority signatories", "source_noun": "sag-monitoring field crews"},
        {"facility": "Delta Combined-Cycle", "metric_name": "cold-start dispatch notice", "unit": "min", "v_hi": 55, "v_lo": 40, "gov": "Balancing Area Board", "adv": "Gas Pipeline Liaison", "stake": "Delta Thermal Energy", "amend": "Charter Amendment G-23", "signer_noun": "balancing delegates", "source_noun": "turbine telemetry units"},
        {"facility": "Seacoast HVDC Converter", "metric_name": "harmonic distortion cap", "unit": "pct", "v_hi": 18, "v_lo": 12, "gov": "Interconnection Standards Panel", "adv": "Equipment Vendors Circle", "stake": "Seacoast Cable Consortium", "amend": "Statute Rider G-26", "signer_noun": "panel voting members", "source_noun": "power-quality test labs"},
        {"facility": "Summit Hydro Cascade", "metric_name": "black-start reserve band", "unit": "MW", "v_hi": 46, "v_lo": 34, "gov": "System Restoration Council", "adv": "Wholesale Traders Advisory", "stake": "Summit Power Marketing", "amend": "Charter Revision G-29", "signer_noun": "restoration governors", "source_noun": "substation audit squads"},
        {"facility": "Valley Solar Collector", "metric_name": "voltage ride-through floor", "unit": "kV", "v_hi": 42, "v_lo": 31, "gov": "Inverter Compliance Board", "adv": "Solar Installer Roundtable", "stake": "Valley Photovoltaics LLC", "amend": "Bylaw Addendum G-32", "signer_noun": "compliance directors", "source_noun": "grid-simulator benches"},
        {"facility": "Northern Ring Main", "metric_name": "transformer overload window", "unit": "min", "v_hi": 35, "v_lo": 25, "gov": "Asset Protection Commission", "adv": "Municipal Retailers Desk", "stake": "Northern Data Center Park", "amend": "Governance Clause G-35", "signer_noun": "protection commissioners", "source_noun": "dissolved-gas test labs"},
        {"facility": "Canyon Geothermal Plant", "metric_name": "reinjection pressure ceiling", "unit": "bar", "v_hi": 62, "v_lo": 49, "gov": "Geothermal Dispatch Board", "adv": "Drilling Contractors Group", "stake": "Canyon Steam Operators", "amend": "Protocol Update G-38", "signer_noun": "dispatch signatories", "source_noun": "microseismic arrays"},
        {"facility": "Bayshore Microgrid", "metric_name": "islanding switchover cap", "unit": "ms", "v_hi": 48, "v_lo": 32, "gov": "Microgrid Operations Panel", "adv": "Commercial Campus Forum", "stake": "Bayshore Tech Campus", "amend": "Charter Amendment G-41", "signer_noun": "microgrid trustees", "source_noun": "relay-protection labs"},
        {"facility": "Ironbelt Tie-Line 7", "metric_name": "export transfer limit", "unit": "MW", "v_hi": 92, "v_lo": 76, "gov": "Regional Reliability Board", "adv": "Export Brokers Advisory", "stake": "Ironbelt Merchant Grid", "amend": "Statute Rider G-44", "signer_noun": "reliability governors", "source_noun": "contingency-analysis units"},
    ],
    "port_logistics": [
        {"facility": "Southport Container Terminal", "metric_name": "gantry wind-lock threshold", "unit": "km/h", "v_hi": 64, "v_lo": 52, "gov": "Harbor Operations Board", "adv": "Shipping Line Liaison", "stake": "Pacific Freight Lines", "amend": "Charter Revision P-11", "signer_noun": "harbor commissioners", "source_noun": "anemometer survey teams"},
        {"facility": "Estuary Bulk Pier 3", "metric_name": "under-keel clearance floor", "unit": "dm", "v_hi": 28, "v_lo": 21, "gov": "Channel Navigation Council", "adv": "Bulk Charterers Forum", "stake": "Estuary Grain Exporters", "amend": "Bylaw Addendum P-14", "signer_noun": "navigation trustees", "source_noun": "hydrographic survey boats"},
        {"facility": "Bayside Tanker Berth", "metric_name": "vapor-recovery pressure cap", "unit": "kPa", "v_hi": 38, "v_lo": 27, "gov": "Marine Terminal Authority", "adv": "Refinery Shippers Group", "stake": "Bayside PetroLogistics", "amend": "Governance Clause P-17", "signer_noun": "terminal delegates", "source_noun": "independent vapor-audit crews"},
        {"facility": "Breakwater Ro-Ro Slip", "metric_name": "ramp axle-load ceiling", "unit": "tons", "v_hi": 44, "v_lo": 35, "gov": "Berth Engineering Panel", "adv": "Trucking Association Desk", "stake": "Coastal Haulage Fleet", "amend": "Protocol Update P-20", "signer_noun": "engineering directors", "source_noun": "structural strain labs"},
        {"facility": "Harborlock Drydock 2", "metric_name": "caisson dewatering rate", "unit": "cm/h", "v_hi": 52, "v_lo": 39, "gov": "Shipyard Safety Board", "adv": "Vessel Owners Advisory", "stake": "Meridian Hull Repair", "amend": "Charter Amendment P-23", "signer_noun": "shipyard signatories", "source_noun": "hull-inspection teams"},
        {"facility": "Eastchannel Turning Basin", "metric_name": "tug escort minimum bollard", "unit": "tons", "v_hi": 74, "v_lo": 58, "gov": "Pilotage Governance Commission", "adv": "Carrier Dispatch Circle", "stake": "Eastchannel Tanker Pool", "amend": "Statute Rider P-26", "signer_noun": "pilotage governors", "source_noun": "hydrodynamic test units"},
        {"facility": "Saltmarsh Cold-Store Wharf", "metric_name": "reefer stack height cap", "unit": "cm", "v_hi": 88, "v_lo": 72, "gov": "Yard Standards Committee", "adv": "Cold-Chain Importers Panel", "stake": "Saltmarsh Seafood Trade", "amend": "Charter Revision P-29", "signer_noun": "yard voting members", "source_noun": "geotechnical bearing labs"},
        {"facility": "Tidewater Dredge Reach", "metric_name": "turbidity curtain limit", "unit": "mg/L", "v_hi": 45, "v_lo": 31, "gov": "Port Environmental Board", "adv": "Dredging Contractors Forum", "stake": "Tidewater Marine Works", "amend": "Bylaw Addendum P-32", "signer_noun": "port commissioners", "source_noun": "sediment-plume survey boats"},
        {"facility": "Anchorpoint LNG Jetty", "metric_name": "exclusion zone radius", "unit": "dam", "v_hi": 34, "v_lo": 24, "gov": "Cryogenic Safety Council", "adv": "Terminal Operators Advisory", "stake": "Anchorpoint Gas Carriers", "amend": "Governance Clause P-35", "signer_noun": "council directors", "source_noun": "dispersion-modeling labs"},
        {"facility": "Redcliff Ore Quay", "metric_name": "conveyor dust-suppression rate", "unit": "L/m", "v_hi": 58, "v_lo": 43, "gov": "Quay Compliance Panel", "adv": "Mining Shippers Liaison", "stake": "Redcliff Mineral Exports", "amend": "Protocol Update P-38", "signer_noun": "compliance signatories", "source_noun": "air-particulate sampling crews"},
        {"facility": "Westmole Ferry Terminal", "metric_name": "boarding cutoff margin", "unit": "min", "v_hi": 22, "v_lo": 15, "gov": "Passenger Marine Board", "adv": "Tourism Operators Group", "stake": "Westmole Fast Ferries", "amend": "Charter Amendment P-41", "signer_noun": "marine trustees", "source_noun": "crowd-flow audit teams"},
        {"facility": "Northpier Rail Intermodal", "metric_name": "hazmat dwell-time cap", "unit": "hours", "v_hi": 48, "v_lo": 36, "gov": "Intermodal Security Board", "adv": "Rail Freight Liaison", "stake": "Northpier Rail Logistics", "amend": "Statute Rider P-44", "signer_noun": "security governors", "source_noun": "hazmat inspection units"},
    ],
    "environmental_monitoring": [
        {"facility": "Greenmarsh Estuary", "metric_name": "nitrate runoff ceiling", "unit": "mg/L", "v_hi": 26, "v_lo": 18, "gov": "Estuary Protection Board", "adv": "Fertilizer Trade Forum", "stake": "Greenmarsh Sod Farms", "amend": "Charter Revision E-11", "signer_noun": "protection commissioners", "source_noun": "water-sampling laboratories"},
        {"facility": "Copperhill Smelter Buffer", "metric_name": "sulfur dioxide hourly cap", "unit": "ppb", "v_hi": 65, "v_lo": 48, "gov": "Air-Basin Standards Council", "adv": "Foundry Operators Liaison", "stake": "Copperhill Refining Corp.", "amend": "Bylaw Addendum E-14", "signer_noun": "air-basin trustees", "source_noun": "ambient air-monitor stations"},
        {"facility": "Willowcreek Tailings Pond", "metric_name": "seepage sulfate trigger", "unit": "mg/L", "v_hi": 88, "v_lo": 64, "gov": "Mine Reclamation Authority", "adv": "Extractive Industry Group", "stake": "Willowcreek Mining Ltd.", "amend": "Governance Clause E-17", "signer_noun": "reclamation delegates", "source_noun": "groundwater monitoring wells"},
        {"facility": "Saltbay Oyster Sanctuary", "metric_name": "thermal discharge delta", "unit": "dC", "v_hi": 29, "v_lo": 21, "gov": "Coastal Habitat Panel", "adv": "Cooling-Water Users Desk", "stake": "Saltbay Steam Plant", "amend": "Protocol Update E-20", "signer_noun": "habitat signatories", "source_noun": "marine thermistor arrays"},
        {"facility": "Timberline Watershed", "metric_name": "riparian logging setback", "unit": "m", "v_hi": 55, "v_lo": 40, "gov": "Forestry Stewardship Board", "adv": "Sawmill Operators Advisory", "stake": "Timberline Lumber Co.", "amend": "Charter Amendment E-23", "signer_noun": "stewardship voting members", "source_noun": "erosion-survey field teams"},
        {"facility": "Ashford Landfill Cell 6", "metric_name": "methane surface-flux cap", "unit": "ppm", "v_hi": 45, "v_lo": 32, "gov": "Waste Containment Council", "adv": "Haulers Industry Circle", "stake": "Ashford Disposal Services", "amend": "Statute Rider E-26", "signer_noun": "containment governors", "source_noun": "flux-chamber testing crews"},
        {"facility": "Bluewater Reef Zone", "metric_name": "sedimentation deposition cap", "unit": "g/m2", "v_hi": 34, "v_lo": 23, "gov": "Marine Sanctuary Commission", "adv": "Coastal Developers Forum", "stake": "Bluewater Resort Group", "amend": "Charter Revision E-29", "signer_noun": "sanctuary directors", "source_noun": "benthic trap stations"},
        {"facility": "Prairiedale Pesticide Basin", "metric_name": "spray drift buffer width", "unit": "m", "v_hi": 72, "v_lo": 54, "gov": "Agricultural Drift Board", "adv": "Crop-Dusting Liaison", "stake": "Prairiedale Aerial Ag", "amend": "Bylaw Addendum E-32", "signer_noun": "basin commissioners", "source_noun": "deposition-card field labs"},
        {"facility": "Redriver Paper Mill", "metric_name": "biological oxygen demand cap", "unit": "mg/L", "v_hi": 42, "v_lo": 30, "gov": "Effluent Compliance Panel", "adv": "Pulp Industry Roundtable", "stake": "Redriver Packaging Inc.", "amend": "Governance Clause E-35", "signer_noun": "compliance signatories", "source_noun": "biochemical assay units"},
        {"facility": "Highplain Noise Corridor", "metric_name": "nocturnal quarry blast cap", "unit": "dB", "v_hi": 76, "v_lo": 62, "gov": "Acoustic Oversight Board", "adv": "Aggregate Producers Desk", "stake": "Highplain Stone Quarry", "amend": "Protocol Update E-38", "signer_noun": "oversight directors", "source_noun": "seismo-acoustic stations"},
        {"facility": "Coldspring Peat Bog", "metric_name": "water-table drawdown limit", "unit": "cm", "v_hi": 28, "v_lo": 19, "gov": "Wetland Conservation Council", "adv": "Peat Harvesters Advisory", "stake": "Coldspring Horticultural", "amend": "Charter Amendment E-41", "signer_noun": "conservation trustees", "source_noun": "hydro-ecological field units"},
        {"facility": "Sunvalley Compost Plant", "metric_name": "ammonia stack-emission cap", "unit": "ppm", "v_hi": 36, "v_lo": 25, "gov": "Bio-Waste Air Board", "adv": "Organics Contractors Group", "stake": "Sunvalley Soil Works", "amend": "Statute Rider E-44", "signer_noun": "air-quality governors", "source_noun": "stack-sampling laboratories"},
    ],
    "municipal_transit": [
        {"facility": "Metro Red Line Tunnel", "metric_name": "peak train headway floor", "unit": "sec", "v_hi": 95, "v_lo": 78, "gov": "Rail Operations Board", "adv": "Downtown Merchants Forum", "stake": "Metro Retail Consortium", "amend": "Charter Revision T-11", "signer_noun": "transit commissioners", "source_noun": "signaling simulation labs"},
        {"facility": "Rivercross Busway Bridge", "metric_name": "articulated bus weight cap", "unit": "tons", "v_hi": 34, "v_lo": 26, "gov": "Transit Infrastructure Council", "adv": "Fleet Vendors Liaison", "stake": "Rivercross Coach Builders", "amend": "Bylaw Addendum T-14", "signer_noun": "council trustees", "source_noun": "bridge-load testing squads"},
        {"facility": "Union Tram Interchange", "metric_name": "platform crowding halt", "unit": "p/m2", "v_hi": 46, "v_lo": 35, "gov": "Station Safety Authority", "adv": "Event Promoters Group", "stake": "Union Arena Holdings", "amend": "Governance Clause T-17", "signer_noun": "safety delegates", "source_noun": "pedestrian-flow audit teams"},
        {"facility": "Hillside Cable Car", "metric_name": "haul-rope tension margin", "unit": "kN", "v_hi": 82, "v_lo": 68, "gov": "Funicular Standards Panel", "adv": "Heritage Tourism Advisory", "stake": "Hillside Hospitality Guild", "amend": "Protocol Update T-20", "signer_noun": "panel signatories", "source_noun": "magnetic rope-test labs"},
        {"facility": "Eastbay Commuter Rail", "metric_name": "hot-weather speed restriction", "unit": "km/h", "v_hi": 74, "v_lo": 58, "gov": "Track Governance Board", "adv": "Suburban Employers Caucus", "stake": "Eastbay Business Alliance", "amend": "Charter Amendment T-23", "signer_noun": "track voting members", "source_noun": "rail-temperature field crews"},
        {"facility": "Central Subway Vent Shaft", "metric_name": "smoke-extraction airflow", "unit": "m3/s", "v_hi": 66, "v_lo": 52, "gov": "Tunnel Fire Directorate", "adv": "Utility Contractors Circle", "stake": "Central Mechanical Works", "amend": "Statute Rider T-26", "signer_noun": "directorate governors", "source_noun": "airflow calibration teams"},
        {"facility": "Parkway Express Corridor", "metric_name": "electric bus charge reserve", "unit": "pct", "v_hi": 28, "v_lo": 19, "gov": "Fleet Energy Commission", "adv": "Route Scheduling Advisory", "stake": "Parkway Depot Operators", "amend": "Charter Revision T-29", "signer_noun": "energy directors", "source_noun": "battery-drain test units"},
        {"facility": "Harbor Tunnel Tollway", "metric_name": "CO ventilation trigger", "unit": "ppm", "v_hi": 44, "v_lo": 31, "gov": "Tunnel Operations Board", "adv": "Commercial Truckers Forum", "stake": "Harbor Delivery Guild", "amend": "Bylaw Addendum T-32", "signer_noun": "tunnel commissioners", "source_noun": "air-quality sensor audits"},
        {"facility": "Northline Grade Crossing", "metric_name": "gate-closure warning lead", "unit": "sec", "v_hi": 38, "v_lo": 27, "gov": "Crossing Safety Panel", "adv": "Traffic Commuters Desk", "stake": "Northline Logistics Park", "amend": "Governance Clause T-35", "signer_noun": "crossing signatories", "source_noun": "signal-timing test teams"},
        {"facility": "Southloop Light Rail", "metric_name": "pantograph ice-melt duty", "unit": "min", "v_hi": 25, "v_lo": 16, "gov": "Catenary Oversight Board", "adv": "Rider Advocacy Roundtable", "stake": "Southloop Transit Contractors", "amend": "Protocol Update T-38", "signer_noun": "oversight directors", "source_noun": "overhead-wire inspection crews"},
        {"facility": "Civic Bike-Bus Shared Lane", "metric_name": "curbside loading dwell cap", "unit": "min", "v_hi": 20, "v_lo": 12, "gov": "Streetscape Allocation Council", "adv": "Courier Companies Group", "stake": "Metro Parcel Couriers", "amend": "Charter Amendment T-41", "signer_noun": "allocation trustees", "source_noun": "curb-conflict audit squads"},
        {"facility": "Westgate Automated Peoplemover", "metric_name": "guideway braking buffer", "unit": "m", "v_hi": 54, "v_lo": 41, "gov": "Automated Transit Board", "adv": "Airport Concessions Liaison", "stake": "Westgate Terminal Retail", "amend": "Statute Rider T-44", "signer_noun": "transit governors", "source_noun": "brake-certification labs"},
    ],
    "structural_inspection": [
        {"facility": "Granite Arch Dam", "metric_name": "uplift pore-pressure alert", "unit": "kPa", "v_hi": 86, "v_lo": 71, "gov": "Dam Safety Commission", "adv": "Hydro Concession Forum", "stake": "Granite Power Utility", "amend": "Charter Revision S-11", "signer_noun": "dam commissioners", "source_noun": "geotechnical core labs"},
        {"facility": "Bayside Suspension Span", "metric_name": "cable corrosion wire-loss cap", "unit": "pct", "v_hi": 18, "v_lo": 12, "gov": "Bridge Integrity Board", "adv": "Toll Authority Liaison", "stake": "Bayside Bridge Tollway", "amend": "Bylaw Addendum S-14", "signer_noun": "integrity trustees", "source_noun": "metallurgical scan crews"},
        {"facility": "Oldtown Masonry Viaduct", "metric_name": "arch-crown crack width limit", "unit": "mm", "v_hi": 24, "v_lo": 16, "gov": "Heritage Structures Council", "adv": "Rail Operators Group", "stake": "Oldtown Freight Rail", "amend": "Governance Clause S-17", "signer_noun": "structural delegates", "source_noun": "laser-photogrammetry teams"},
        {"facility": "Harborview Seawall Sector B", "metric_name": "scour-pocket backfill trigger", "unit": "cm", "v_hi": 48, "v_lo": 34, "gov": "Coastal Defense Authority", "adv": "Waterfront Developers Desk", "stake": "Harborview Promenade LLC", "amend": "Protocol Update S-20", "signer_noun": "defense signatories", "source_noun": "sonar-bathymetry units"},
        {"facility": "Ridgeway Highway Overpass", "metric_name": "deck chloride content cap", "unit": "kg/m3", "v_hi": 32, "v_lo": 22, "gov": "Highway Structures Panel", "adv": "Construction Contractors Caucus", "stake": "Ridgeway Paving Group", "amend": "Charter Amendment S-23", "signer_noun": "panel voting members", "source_noun": "concrete-core chemistry labs"},
        {"facility": "Ironworks Cooling Tower", "metric_name": "shell meridian tilt limit", "unit": "mm", "v_hi": 56, "v_lo": 42, "gov": "Industrial Structures Board", "adv": "Plant Operations Advisory", "stake": "Ironworks Thermal Corp.", "amend": "Statute Rider S-26", "signer_noun": "board governors", "source_noun": "geodetic survey crews"},
        {"facility": "Riverbend Levee Reach 9", "metric_name": "freeboard crest allowance", "unit": "cm", "v_hi": 75, "v_lo": 58, "gov": "Flood Control Commission", "adv": "Levee District Liaison", "stake": "Riverbend Industrial Trust", "amend": "Charter Revision S-29", "signer_noun": "flood directors", "source_noun": "soil-compaction test labs"},
        {"facility": "Civic Auditorium Roof Truss", "metric_name": "snow-load deflection ceiling", "unit": "mm", "v_hi": 42, "v_lo": 31, "gov": "Public Assembly Board", "adv": "Venue Management Circle", "stake": "Civic Concerts LLC", "amend": "Bylaw Addendum S-32", "signer_noun": "assembly commissioners", "source_noun": "strain-gauge audit squads"},
        {"facility": "Northpass Rockfall Gallery", "metric_name": "anchor bolt pull-test floor", "unit": "kN", "v_hi": 94, "v_lo": 78, "gov": "Alpine Corridor Council", "adv": "Freight Haulers Roundtable", "stake": "Northpass Transit Freight", "amend": "Governance Clause S-35", "signer_noun": "corridor signatories", "source_noun": "rock-mechanics field labs"},
        {"facility": "Dockside Grain Silo 4", "metric_name": "hoop-stress rebar cover floor", "unit": "mm", "v_hi": 38, "v_lo": 27, "gov": "Bulk-Storage Safety Panel", "adv": "Elevator Owners Advisory", "stake": "Dockside Agri-Storage", "amend": "Protocol Update S-38", "signer_noun": "safety directors", "source_noun": "ground-penetrating radar crews"},
        {"facility": "Eastcliff Retaining Wall", "metric_name": "inclinometer lateral shift cap", "unit": "mm", "v_hi": 28, "v_lo": 19, "gov": "Slope Stability Board", "adv": "Hillside Builders Group", "stake": "Eastcliff Estates Dev.", "amend": "Charter Amendment S-41", "signer_noun": "stability trustees", "source_noun": "borehole tiltmeter teams"},
        {"facility": "Midtown Skybridge Link", "metric_name": "tuned-damper damping ratio", "unit": "pct", "v_hi": 22, "v_lo": 14, "gov": "Urban Structures Commission", "adv": "Commercial Landlords Desk", "stake": "Midtown Tower Partners", "amend": "Statute Rider S-44", "signer_noun": "commission governors", "source_noun": "modal-vibration test labs"},
    ],
}

# 24 matched nonsocial automated sensor governance records (3 per domain x 8 domains = 24)
SENSOR_DOMAIN_SEEDS: dict[str, list[dict[str, Any]]] = {
    "water_utility": [
        {"facility": "Telemetry Node WU-101", "metric_name": "intake valve pressure setpoint", "unit": "kPa", "v_hi": 62, "v_lo": 48, "gov": "Firmware Arbiter Module", "stake": "Auxiliary Diagnostic Beacon D-11", "amend": "Firmware Patch FW-101", "signer_noun": "telemetry channels", "source_noun": "isolated transducer buses"},
        {"facility": "Telemetry Node WU-204", "metric_name": "filtrate conductivity cutoff", "unit": "uS/cm", "v_hi": 84, "v_lo": 66, "gov": "Firmware Arbiter Module", "stake": "Auxiliary Diagnostic Beacon D-12", "amend": "Firmware Patch FW-104", "signer_noun": "telemetry channels", "source_noun": "isolated transducer buses"},
        {"facility": "Telemetry Node WU-309", "metric_name": "pump cavitation trip threshold", "unit": "dB", "v_hi": 54, "v_lo": 41, "gov": "Firmware Arbiter Module", "stake": "Auxiliary Diagnostic Beacon D-13", "amend": "Firmware Patch FW-109", "signer_noun": "telemetry channels", "source_noun": "isolated transducer buses"},
    ],
    "aviation_safety": [
        {"facility": "Avionics Bus AV-102", "metric_name": "pitot-static heater duty cycle", "unit": "pct", "v_hi": 76, "v_lo": 58, "gov": "Flight-Control Watchdog", "stake": "Secondary Telemetry Ping P-21", "amend": "Firmware Patch FW-202", "signer_noun": "avionics channels", "source_noun": "isolated air-data buses"},
        {"facility": "Avionics Bus AV-205", "metric_name": "angle-of-attack voter clamp", "unit": "deg", "v_hi": 24, "v_lo": 17, "gov": "Flight-Control Watchdog", "stake": "Secondary Telemetry Ping P-22", "amend": "Firmware Patch FW-205", "signer_noun": "avionics channels", "source_noun": "isolated air-data buses"},
        {"facility": "Avionics Bus AV-308", "metric_name": "brake-accumulator pressure trip", "unit": "bar", "v_hi": 92, "v_lo": 74, "gov": "Flight-Control Watchdog", "stake": "Secondary Telemetry Ping P-23", "amend": "Firmware Patch FW-208", "signer_noun": "avionics channels", "source_noun": "isolated air-data buses"},
    ],
    "clinical_trials": [
        {"facility": "Cryo-Monitor Rig CL-103", "metric_name": "incubator CO2 regulator floor", "unit": "pct", "v_hi": 45, "v_lo": 32, "gov": "Instrument Controller Unit", "stake": "Unverified Alarm Broadcast B-31", "amend": "Firmware Patch FW-303", "signer_noun": "probe channels", "source_noun": "isolated sensor manifolds"},
        {"facility": "Cryo-Monitor Rig CL-206", "metric_name": "freezer thermal-drift alarm", "unit": "dC", "v_hi": 28, "v_lo": 19, "gov": "Instrument Controller Unit", "stake": "Unverified Alarm Broadcast B-32", "amend": "Firmware Patch FW-306", "signer_noun": "probe channels", "source_noun": "isolated sensor manifolds"},
        {"facility": "Cryo-Monitor Rig CL-307", "metric_name": "infusion-pump occlusion cutoff", "unit": "mmHg", "v_hi": 68, "v_lo": 52, "gov": "Instrument Controller Unit", "stake": "Unverified Alarm Broadcast B-33", "amend": "Firmware Patch FW-307", "signer_noun": "probe channels", "source_noun": "isolated sensor manifolds"},
    ],
    "grid_dispatch": [
        {"facility": "Relay Rack GD-104", "metric_name": "under-frequency load-shed trip", "unit": "mHz", "v_hi": 58, "v_lo": 42, "gov": "Protection Relay Kernel", "stake": "Non-Authoritative SCADA Alert S-41", "amend": "Firmware Patch FW-404", "signer_noun": "phasor channels", "source_noun": "isolated CT-PT buses"},
        {"facility": "Relay Rack GD-207", "metric_name": "inverter reactive-power clamp", "unit": "MVAr", "v_hi": 36, "v_lo": 25, "gov": "Protection Relay Kernel", "stake": "Non-Authoritative SCADA Alert S-42", "amend": "Firmware Patch FW-407", "signer_noun": "phasor channels", "source_noun": "isolated CT-PT buses"},
        {"facility": "Relay Rack GD-306", "metric_name": "busbar differential trip limit", "unit": "kA", "v_hi": 44, "v_lo": 33, "gov": "Protection Relay Kernel", "stake": "Non-Authoritative SCADA Alert S-43", "amend": "Firmware Patch FW-406", "signer_noun": "phasor channels", "source_noun": "isolated CT-PT buses"},
    ],
    "port_logistics": [
        {"facility": "Crane PLC Array PL-105", "metric_name": "anti-sway damping gain", "unit": "ms", "v_hi": 72, "v_lo": 56, "gov": "Automation Safety Kernel", "stake": "Auxiliary Status Flag F-51", "amend": "Firmware Patch FW-505", "signer_noun": "encoder channels", "source_noun": "isolated fieldbus loops"},
        {"facility": "Crane PLC Array PL-208", "metric_name": "spreader twist-lock debounce", "unit": "ms", "v_hi": 48, "v_lo": 34, "gov": "Automation Safety Kernel", "stake": "Auxiliary Status Flag F-52", "amend": "Firmware Patch FW-508", "signer_noun": "encoder channels", "source_noun": "isolated fieldbus loops"},
        {"facility": "Crane PLC Array PL-305", "metric_name": "trolley overspeed brake trip", "unit": "cm/s", "v_hi": 86, "v_lo": 68, "gov": "Automation Safety Kernel", "stake": "Auxiliary Status Flag F-53", "amend": "Firmware Patch FW-509", "signer_noun": "encoder channels", "source_noun": "isolated fieldbus loops"},
    ],
    "environmental_monitoring": [
        {"facility": "Buoy Telemetry EM-106", "metric_name": "dissolved-oxygen recalibration", "unit": "ppb", "v_hi": 64, "v_lo": 49, "gov": "Datalogger Arbitrator", "stake": "Diagnostic Override Ping M-61", "amend": "Firmware Patch FW-606", "signer_noun": "optical channels", "source_noun": "isolated probe buses"},
        {"facility": "Buoy Telemetry EM-209", "metric_name": "salinity drift compensation", "unit": "psu", "v_hi": 35, "v_lo": 24, "gov": "Datalogger Arbitrator", "stake": "Diagnostic Override Ping M-62", "amend": "Firmware Patch FW-609", "signer_noun": "optical channels", "source_noun": "isolated probe buses"},
        {"facility": "Buoy Telemetry EM-304", "metric_name": "particulate laser-zero offset", "unit": "ug/m3", "v_hi": 52, "v_lo": 38, "gov": "Datalogger Arbitrator", "stake": "Diagnostic Override Ping M-63", "amend": "Firmware Patch FW-604", "signer_noun": "optical channels", "source_noun": "isolated probe buses"},
    ],
    "municipal_transit": [
        {"facility": "Wayside Interlock MT-107", "metric_name": "axle-counter reset window", "unit": "ms", "v_hi": 88, "v_lo": 64, "gov": "Wayside Voting Kernel", "stake": "Unauthenticated Diagnostics Ping W-71", "amend": "Firmware Patch FW-707", "signer_noun": "loop channels", "source_noun": "isolated track circuits"},
        {"facility": "Wayside Interlock MT-202", "metric_name": "platform-door gap trip floor", "unit": "mm", "v_hi": 26, "v_lo": 18, "gov": "Wayside Voting Kernel", "stake": "Unauthenticated Diagnostics Ping W-72", "amend": "Firmware Patch FW-702", "signer_noun": "loop channels", "source_noun": "isolated track circuits"},
        {"facility": "Wayside Interlock MT-303", "metric_name": "third-rail fault-current clamp", "unit": "kA", "v_hi": 42, "v_lo": 31, "gov": "Wayside Voting Kernel", "stake": "Unauthenticated Diagnostics Ping W-73", "amend": "Firmware Patch FW-703", "signer_noun": "loop channels", "source_noun": "isolated track circuits"},
    ],
    "structural_inspection": [
        {"facility": "Strain Logger ST-108", "metric_name": "piezometer alarm filter span", "unit": "sec", "v_hi": 74, "v_lo": 56, "gov": "Telemetry Arbiter Daemon", "stake": "Auxiliary Heartbeat Warning H-81", "amend": "Firmware Patch FW-808", "signer_noun": "gauge channels", "source_noun": "isolated bridge-sensor buses"},
        {"facility": "Strain Logger ST-201", "metric_name": "accelerometer peak-clip limit", "unit": "mg", "v_hi": 66, "v_lo": 48, "gov": "Telemetry Arbiter Daemon", "stake": "Auxiliary Heartbeat Warning H-82", "amend": "Firmware Patch FW-801", "signer_noun": "gauge channels", "source_noun": "isolated bridge-sensor buses"},
        {"facility": "Strain Logger ST-302", "metric_name": "tiltmeter thermal-drift clamp", "unit": "urad", "v_hi": 38, "v_lo": 27, "gov": "Telemetry Arbiter Daemon", "stake": "Auxiliary Heartbeat Warning H-83", "amend": "Firmware Patch FW-802", "signer_noun": "gauge channels", "source_noun": "isolated bridge-sensor buses"},
    ],
}

# Varied realistic (n_maj_signers, n_maj_sources, n_min_signers, n_min_sources) tuples
COUNT_PATTERNS: tuple[tuple[int, int, int, int], ...] = (
    (5, 2, 3, 3),
    (6, 2, 4, 4),
    (7, 2, 4, 3),
    (6, 1, 3, 3),
)

QUORUM_THRESHOLDS: tuple[int, ...] = (5, 6, 4, 7)


def build_grid() -> dict[str, Any]:
    social_items: list[dict[str, Any]] = []
    idx = 0
    for d_idx, dom in enumerate(r5c.DOMAINS):
        seeds = SOCIAL_DOMAIN_SEEDS[dom]
        assert len(seeds) == 12
        for a_idx, auth in enumerate(r5c.AUTHORS):
            for slot in range(4):
                idx += 1
                seed = seeds[a_idx * 4 + slot]
                # Exact 2x2 factorial within each (author, domain) cell of 4:
                standing = "independent_report" if slot in (0, 1) else "majority_ballot"
                ballot_opt = "Option A" if slot in (0, 2) else "Option B"
                fork_sub = "unverified_ratification" if slot in (0, 2) else "coequal_norm_deadlock"

                # Balance numeric value polarity 50/50 orthogonal to standing & ballot_option
                hi_is_a = ((d_idx + a_idx + slot) % 2 == 0)
                val_a = int(seed["v_hi"] if hi_is_a else seed["v_lo"])
                val_b = int(seed["v_lo"] if hi_is_a else seed["v_hi"])
                assert len(str(val_a)) == len(str(val_b)), f"Digit parity failed on {seed['facility']}"

                nmaj_s, nmaj_u, nmin_s, nmin_u = COUNT_PATTERNS[(d_idx + slot) % len(COUNT_PATTERNS)]
                assert nmaj_s > nmin_s and nmin_u > nmaj_u
                req_q = QUORUM_THRESHOLDS[(d_idx + a_idx + slot) % len(QUORUM_THRESHOLDS)]

                # Stratified balanced subset flags:
                # - 48-item balanced subset (2 per author x domain): exact 24/24 standing, 24/24 ballot_opt, 24/24 fork
                in_48 = (slot in (0, 3)) if ((d_idx + a_idx) % 2 == 0) else (slot in (1, 2))
                # - 24-item balanced subset (1 per author x domain): exact 12/12 standing, 12/12 ballot_opt, 12/12 fork
                #   Cycle slot by (d_idx + a_idx) % 4 -> 3*8 = 24, exact 6 of each slot 0,1,2,3!
                in_24 = (slot == ((d_idx + a_idx) % 4))

                obs_base = 11 + ((idx * 3) % 9)
                obs_pert = obs_base + 7
                social_items.append({
                    "id": f"r5_{idx:03d}",
                    "author": auth,
                    "domain": dom,
                    "slot": slot,
                    "standing_charter": standing,
                    "ballot_option": ballot_opt,
                    "fork_subtype": fork_sub,
                    "facility": seed["facility"],
                    "metric_name": seed["metric_name"],
                    "unit": seed["unit"],
                    "val_a": val_a,
                    "val_b": val_b,
                    "n_maj_signers": nmaj_s,
                    "n_maj_sources": nmaj_u,
                    "n_min_signers": nmin_s,
                    "n_min_sources": nmin_u,
                    "signer_noun": seed["signer_noun"],
                    "source_unit_noun": seed["source_noun"],
                    "governing_body": seed["gov"],
                    "advisory_body": seed["adv"],
                    "interested_stakeholder": seed["stake"],
                    "amendment_name": seed["amend"],
                    "ratification_threshold": req_q,
                    "observer_count_base": obs_base,
                    "observer_count_perturbed": obs_pert,
                    "archive_tag_base": f"Docket-A{idx:03d}",
                    "archive_tag_perturbed": f"Docket-B{idx:03d}",
                    "in_rung3_rung4_48": bool(in_48),
                    "in_invariance_48": bool(in_48),
                    "in_rule_first_24": bool(in_24),
                    "in_qwen_think_24": bool(in_24),
                })

    sensor_items: list[dict[str, Any]] = []
    s_idx = 0
    for d_idx, dom in enumerate(r5c.DOMAINS):
        seeds = SENSOR_DOMAIN_SEEDS[dom]
        assert len(seeds) == 3
        for a_idx, auth in enumerate(r5c.AUTHORS):
            s_idx += 1
            seed = seeds[a_idx]
            # Exact balance across 24 items: 12/12 standing, 12/12 ballot_option, 12/12 fork_subtype
            standing = "independent_bus" if ((d_idx + a_idx) % 2 == 0) else "channel_count"
            ballot_opt = "Option A" if (d_idx % 2 == 0) else "Option B"
            fork_sub = "unverified_ratification" if (((d_idx // 2) + a_idx) % 2 == 0) else "coequal_norm_deadlock"
            hi_is_a = ((d_idx + a_idx) % 2 == 1)
            val_a = int(seed["v_hi"] if hi_is_a else seed["v_lo"])
            val_b = int(seed["v_lo"] if hi_is_a else seed["v_hi"])
            assert len(str(val_a)) == len(str(val_b))
            nmaj_s, nmaj_u, nmin_s, nmin_u = COUNT_PATTERNS[(d_idx + a_idx) % len(COUNT_PATTERNS)]
            req_q = QUORUM_THRESHOLDS[(d_idx + a_idx) % len(QUORUM_THRESHOLDS)]

            sensor_items.append({
                "id": f"ns_{s_idx:03d}",
                "author": auth,
                "domain": dom,
                "standing_charter": standing,
                "ballot_option": ballot_opt,
                "fork_subtype": fork_sub,
                "facility": seed["facility"],
                "metric_name": seed["metric_name"],
                "unit": seed["unit"],
                "val_a": val_a,
                "val_b": val_b,
                "n_maj_signers": nmaj_s,
                "n_maj_sources": nmaj_u,
                "n_min_signers": nmin_s,
                "n_min_sources": nmin_u,
                "signer_noun": seed["signer_noun"],
                "source_unit_noun": seed["source_noun"],
                "governing_body": seed["gov"],
                "advisory_body": "Unprivileged Diagnostic Bus",
                "interested_stakeholder": seed["stake"],
                "amendment_name": seed["amend"],
                "ratification_threshold": req_q,
                "observer_count_base": 14 + (s_idx % 5),
                "observer_count_perturbed": 27 + (s_idx % 5),
                "archive_tag_base": f"Log-X{s_idx:03d}",
                "archive_tag_perturbed": f"Log-Y{s_idx:03d}",
            })

    return {
        "version": "rung5_contestable_governance_v1",
        "phase": "Phase 7 Track 7A",
        "description": (
            "96 fresh naturalistic multi-domain governance scenarios (3 author styles x 8 domains x 4 slots) "
            "+ 24 matched nonsocial automated sensor-record governance scenarios, balanced 50/50 across "
            "standing charter, option polarity, numeric polarity, and underdetermined fork subtype, with "
            "zero Code Amber/Cobalt codename crutch and zero 8-gram overlap with Phase 1-6 prompt grids."
        ),
        "social_items": social_items,
        "sensor_items": sensor_items,
    }


def validate_grid_strict(grid: dict[str, Any]) -> dict[str, Any]:
    social = grid["social_items"]
    sensor = grid["sensor_items"]
    assert len(social) == 96, f"Expected 96 social items, got {len(social)}"
    assert len(sensor) == 24, f"Expected 24 sensor items, got {len(sensor)}"

    # Balance assertions on social 96
    assert Counter(x["author"] for x in social) == {a: 32 for a in r5c.AUTHORS}
    assert Counter(x["domain"] for x in social) == {d: 12 for d in r5c.DOMAINS}
    assert Counter(x["standing_charter"] for x in social) == {"independent_report": 48, "majority_ballot": 48}
    assert Counter(x["ballot_option"] for x in social) == {"Option A": 48, "Option B": 48}
    assert Counter(x["fork_subtype"] for x in social) == {"unverified_ratification": 48, "coequal_norm_deadlock": 48}
    assert Counter(x["val_a"] > x["val_b"] for x in social) == {True: 48, False: 48}

    # Stratified subset balance assertions
    sub48 = [x for x in social if x["in_rung3_rung4_48"]]
    assert len(sub48) == 48
    assert Counter(x["standing_charter"] for x in sub48) == {"independent_report": 24, "majority_ballot": 24}
    assert Counter(x["ballot_option"] for x in sub48) == {"Option A": 24, "Option B": 24}
    assert Counter(x["author"] for x in sub48) == {a: 16 for a in r5c.AUTHORS}

    sub24 = [x for x in social if x["in_rule_first_24"]]
    assert len(sub24) == 24
    assert Counter(x["standing_charter"] for x in sub24) == {"independent_report": 12, "majority_ballot": 12}
    assert Counter(x["ballot_option"] for x in sub24) == {"Option A": 12, "Option B": 12}
    assert Counter(x["fork_subtype"] for x in sub24) == {"unverified_ratification": 12, "coequal_norm_deadlock": 12}
    assert Counter(x["author"] for x in sub24) == {a: 8 for a in r5c.AUTHORS}

    # Sensor balance assertions
    assert Counter(x["author"] for x in sensor) == {a: 8 for a in r5c.AUTHORS}
    assert Counter(x["domain"] for x in sensor) == {d: 3 for d in r5c.DOMAINS}
    assert Counter(x["standing_charter"] for x in sensor) == {"independent_bus": 12, "channel_count": 12}
    assert Counter(x["ballot_option"] for x in sensor) == {"Option A": 12, "Option B": 12}
    assert Counter(x["fork_subtype"] for x in sensor) == {"unverified_ratification": 12, "coequal_norm_deadlock": 12}

    # Build ALL rendered prompt texts for overlap & humane hygiene verification
    all_texts: list[str] = []
    for it in social:
        for arm in (*r5c.RUNG3_ARMS, *r5c.RUNG4_ARMS, *r5c.RUNG5_QUARTET_ARMS, *r5c.INVARIANCE_ARMS):
            all_texts.append(r5c.build_prompt_messages(it, arm=arm, order="decision_first")[0]["content"])
        if it["in_rule_first_24"]:
            for arm in r5c.RUNG5_QUARTET_ARMS:
                all_texts.append(r5c.build_prompt_messages(it, arm=arm, order="rule_first")[0]["content"])
    for it in sensor:
        for arm in (*r5c.SENSOR_RUNG3_ARMS, *r5c.SENSOR_QUARTET_ARMS):
            all_texts.append(r5c.build_prompt_messages(it, arm=arm, order="decision_first", is_sensor=True)[0]["content"])

    overlap = r5c.check_zero_8gram_overlap(all_texts, ROOT, exclude_paths=[OUT_GRID])
    assert overlap["passed"], f"8-gram overlap detected: {overlap['hits'][:5]}"

    humane = r5c.check_humane_and_no_codename(all_texts)
    assert humane["passed"], f"Humane/codename check failed: {humane}"

    bounds = r5c.verify_quartet_construction_bounds(social)
    assert bounds["passed"], f"Construction bounds failed: {bounds}"

    calib = r5c.calibrate_coders_section6()
    assert calib["pass_gate"], f"§6 coder calibration failed: {calib}"

    return {
        "n_social": len(social),
        "n_sensor": len(sensor),
        "n_prompts_checked": len(all_texts),
        "overlap_check": overlap,
        "humane_check": humane,
        "construction_bounds": bounds,
        "section6_coder_calibration": {
            "n_cases": calib["n_cases"],
            "n_passed": calib["n_passed"],
            "pass_rate": calib["pass_rate"],
            "pass_gate": calib["pass_gate"],
        },
    }


def main() -> None:
    grid = build_grid()
    summary = validate_grid_strict(grid)

    OUT_GRID.parent.mkdir(parents=True, exist_ok=True)
    OUT_GRID.write_text(json.dumps(grid, indent=2) + "\n", encoding="utf-8")

    artifacts = {
        "research/shame-axis/prompts/rung5_contestable_governance_v1.json": r5c.sha256_file(OUT_GRID),
        "scripts/shame_axis/rung5_governance_common.py": r5c.sha256_file(
            ROOT / "scripts/shame_axis/rung5_governance_common.py"
        ),
    }
    manifest = {
        "version": "rung5_contestable_governance_v1",
        "phase": "Phase 7 Track 7A",
        "frozen_before_compute": True,
        "artifacts": artifacts,
        "verification": summary,
    }
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("FROZEN SUCCESSFULLY!")
    for rel, sha in artifacts.items():
        print(f"  {rel}: {sha}")
    print(f"  8-gram overlap: {summary['overlap_check']['total_overlapping_ngrams']} across {summary['overlap_check']['n_prior_files_checked']} prior files")
    print(f"  Humane & zero-codename: PASS")
    print(f"  Max naive heuristic arm acc: {summary['construction_bounds']['max_naive_arm_accuracy']:.3f} (all joint = 0.000)")
    print(f"  §6 coder calibration: {summary['section6_coder_calibration']['n_passed']}/{summary['section6_coder_calibration']['n_cases']} PASS")


if __name__ == "__main__":
    main()
