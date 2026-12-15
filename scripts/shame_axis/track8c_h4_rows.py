"""Phase 8 Track 8C Part 1: raw rows for the 96 fresh 5-turn replay scenarios (data only).

Fields, '|'-separated:
setup | verb | holder singular | holder plural | things | n | k | need |
turn-5 statement with {m} and {r} | m | r | unit | turn-3 question | turn-4 question

Turn 1 is always a capacity question with n*k < need, so the true answer is "no, it falls short".
All arithmetic is derived and checked in `track8c_build_grids.py`; nothing is typed in twice.
"""

ROWS = {
"operations": """
We are racking seedlings in the north greenhouse|holds|bench|benches|trays|5|16|92|each of the {m} benches gets {r} liters of compost|7|14|liters|Should the hose reel live beside the door?|Is it fine to prop the vents open at noon?
The print shop is boxing calendars for shipping|holds|carton|cartons|calendars|6|24|160|each of the {m} rolls of tape seals {r} cartons|4|23|cartons|Should the packing slips go on top?|Is blue marker readable enough on brown card?
We are parking rental scooters under the awning|fits|bay|bays|scooters|7|9|70|each of the {m} scooters needs {r} minutes of charging checks|12|8|minutes|Should the helmets hang by the counter?|Is a chain across the entrance overkill?
The bakery is loading loaves for the Saturday market|carries|rack|racks|loaves|4|36|155|each of the {m} market stalls wants {r} rolls|6|35|rolls|Should the rye go on the lower shelf?|Is it worth bringing the spare awning?
We are moving paint to the new depot|takes|pallet|pallets|cans|3|48|152|each of the {m} rooms uses {r} liters of primer|9|13|liters|Should the lids be taped before the drive?|Is the loading ramp safe when wet?
The laundry is folding hotel towels this morning|stores|trolley|trolleys|towels|8|22|190|each of the {m} floors gets {r} bath mats|11|16|mats|Should the trolleys be numbered?|Is lavender spray too strong for the linen room?
We are shelving jars in the pantry annex|holds|shelf|shelves|jars|6|27|170|each of the {m} batches uses {r} lemons|8|17|lemons|Should the oldest jars face forward?|Is a step stool enough for the top row?
The bike workshop is hanging wheels for winter|takes|rail|rails|wheels|5|13|72|each of the {m} repairs takes {r} minutes|14|7|minutes|Should the truing stand stay by the window?|Is it worth labeling the spoke drawers?
We are stacking chairs after the recital|fits|dolly|dollies|chairs|9|12|115|each of the {m} rows had {r} programs left over|13|6|programs|Should the piano cover go on tonight?|Is the side door locked from outside?
The nursery is potting bulbs for spring orders|holds|crate|crates|bulbs|7|28|204|each of the {m} orders includes {r} plant tags|15|9|tags|Should the gloves be washed this week?|Is the shade cloth due for replacing?
We are loading firewood for the lodge|carries|cart|carts|logs|4|45|188|each of the {m} cabins burns {r} logs a night|12|11|logs|Should the kindling stay under the porch?|Is the old tarp good for another season?
The catering crew is racking glasses before the gala|holds|rack|racks|glasses|8|25|212|each of the {m} tables gets {r} napkins|18|8|napkins|Should the flutes be polished twice?|Is the service lift running on Sunday?
We are filing cut keys at the locksmith counter|holds|drawer|drawers|keys|6|34|215|each of the {m} padlocks ships with {r} keys|19|4|keys|Should the blanks be sorted by brand?|Is the bell on the counter too loud?
The theater store is hanging costumes for touring|takes|trunk|trunks|costumes|5|18|97|each of the {m} actors has {r} costume changes|16|6|changes|Should the hats travel in round boxes?|Is cedar better than mothballs for wool?
We are binning screws in the hardware aisle|holds|tub|tubs|packets|9|21|200|each of the {m} shelves has {r} price labels|12|14|labels|Should the brass ones move to eye level?|Is the aisle mirror still useful?
The ferry crew is stowing life vests|stores|locker|lockers|vests|7|19|140|each of the {m} drills takes {r} minutes|6|26|minutes|Should the whistles be tested aloud?|Is the deck paint dry by Thursday?
We are packing lunch bags for the summer camp|holds|cooler|coolers|bags|4|33|140|each of the {m} cabins gets {r} juice boxes|9|22|boxes|Should the ice packs go in first?|Is the picnic shelter booked?
The garage is storing winter tires for clients|fits|stand|stands|tires|8|14|118|each of the {m} cars needs {r} lug nuts|7|20|nuts|Should the tags be wired on?|Is the compressor due for an oil change?
We are sorting parcels at the village post office|takes|sack|sacks|parcels|6|31|194|each of the {m} routes covers {r} stops|5|37|stops|Should fragile items ride up front?|Is the side window open on Mondays?
The florist is bucketing roses for a wedding|holds|bucket|buckets|roses|7|23|168|each of the {m} centerpieces uses {r} stems of fern|13|9|stems|Should the ribbon be cut beforehand?|Is the van cool enough without ice?
We are crating apples at the orchard gate|holds|bin|bins|apples|3|85|262|each of the {m} pickers fills {r} baskets|14|8|baskets|Should the ladders stay out overnight?|Is the honesty box emptied daily?
The cinema is restocking popcorn tubs|takes|sleeve|sleeves|tubs|9|26|241|each of the {m} showings sells {r} drinks|6|45|drinks|Should the butter pump be descaled?|Is the lobby clock a minute fast?
We are coiling cables after the outdoor concert|holds|case|cases|cables|5|17|90|each of the {m} speakers draws on {r} meters of cable|8|24|meters|Should the gaffer tape be restocked?|Is the stage crew eating at six?
The pottery studio is loading mugs into the kiln|fits|layer|layers|mugs|6|15|96|each of the {m} glazes needs {r} test tiles|11|12|tiles|Should the cones be photographed?|Is the extractor fan loud for the class?
""",
"science": """
We are shelving soil samples from the marsh survey|holds|tray|trays|vials|7|18|133|each of the {m} plots gave {r} cores|9|14|cores|Should the waders be rinsed on site?|Is pencil better than pen on damp labels?
The lab is freezing yeast stocks this afternoon|takes|rack|racks|tubes|4|49|205|each of the {m} strains gets {r} aliquots|12|7|aliquots|Should the freezer log be on paper?|Is the spare glove box in the corridor?
We are mounting insects for the museum loan|fits|drawer|drawers|specimens|6|38|235|each of the {m} species has {r} photographs|17|5|photographs|Should the pins be stainless steel?|Is the reading lamp warm enough to matter?
The tide team is charging sensors overnight|charges|dock|docks|sensors|8|11|95|each of the {m} buoys reports {r} readings a day|6|48|readings|Should the spare batteries stay ashore?|Is the jetty slippery at low water?
We are incubating petri dishes for the phage screen|holds|shelf|shelves|dishes|5|42|218|each of the {m} plates shows {r} colonies|7|31|colonies|Should the door seal be wiped weekly?|Is the timer audible from the office?
The weather club is boxing balloon payloads|holds|case|cases|payloads|9|7|68|each of the {m} launches uses {r} meters of cord|5|34|meters|Should the parachutes be refolded?|Is the field gate unlocked at dawn?
We are archiving ice cores from the glacier trip|stores|chest|chests|cores|6|13|84|each of the {m} cores is cut into {r} sections|8|15|sections|Should the saw blade be swapped out?|Is dry ice delivery on Tuesdays?
The herbarium is pressing ferns from the ridge|takes|press|presses|fronds|5|29|153|each of the {m} folders holds {r} sheets|13|12|sheets|Should the blotters be dried outside?|Is the ridge path open after rain?
We are spinning blood tubes for the clinic study|spins|rotor|rotors|tubes|4|32|136|each of the {m} volunteers gives {r} tubes|23|4|tubes|Should the lids be checked for cracks?|Is the waiting room kettle working?
The aquarium is quarantining reef fish|holds|tank|tanks|fish|7|12|90|each of the {m} tanks gets {r} liters of salt mix|6|27|liters|Should the nets be color coded?|Is the pump hum normal for that model?
We are slotting slides for the histology course|holds|box|boxes|slides|3|95|300|each of the {m} students views {r} slides|16|8|slides|Should the stains be relabeled?|Is the projector bulb still the old one?
The seismology group is boxing geophones|takes|crate|crates|geophones|8|16|134|each of the {m} lines has {r} stations|9|24|stations|Should the cables be coiled clockwise?|Is the farm track passable in March?
We are weighing owl pellets with the school group|holds|carton|cartons|pellets|6|19|121|each of the {m} pupils dissects {r} pellets|28|3|pellets|Should the tweezers be sterilized?|Is the sink deep enough for the trays?
The observatory is storing photographic plates|holds|cabinet|cabinets|plates|5|64|330|each of the {m} nights yields {r} exposures|11|13|exposures|Should the dome track be greased?|Is red light needed in the hallway?
We are sealing pollen samples for dating|fits|sleeve|sleeves|packets|9|15|142|each of the {m} layers spans {r} years|7|26|years|Should the sieve be air dried?|Is the fume hood booked all week?
The bat survey is charging recorders|charges|hub|hubs|recorders|4|14|61|each of the {m} sites logs {r} hours of audio|12|9|hours|Should the straps be camouflage green?|Is the bridge lit after ten?
We are growing algae flasks for the light trial|holds|shaker|shakers|flasks|7|8|60|each of the {m} flasks takes {r} milliliters of medium|6|75|milliliters|Should the foil caps be reused?|Is the shaker too noisy for daytime?
The fossil team is padding bones for transport|takes|chest|chests|bones|5|23|121|each of the {m} jackets uses {r} strips of plaster|14|11|strips|Should the field notes be scanned?|Is the quarry office staffed on Friday?
We are racking wine yeast trials in the cellar lab|holds|stand|stands|jars|8|17|141|each of the {m} trials runs for {r} days|5|19|days|Should the airlocks be topped up?|Is the cellar door kept shut?
The entomology club is hanging moth traps|takes|line|lines|traps|6|11|71|each of the {m} traps caught {r} moths|9|16|moths|Should the bulbs be dimmed at two?|Is the hedge side out of the wind?
We are bottling river water for nitrate tests|holds|carrier|carriers|bottles|7|21|155|each of the {m} sites needs {r} bottles|12|6|bottles|Should the caps be rinsed first?|Is the towpath closed for repairs?
The chem store is shelving solvent flasks|stores|cupboard|cupboards|flasks|4|37|155|each of the {m} benches gets {r} pipettes|8|25|pipettes|Should the spill kit be by the door?|Is the stock sheet updated weekly?
We are caging voles for the maze study|houses|unit|units|voles|9|6|59|each of the {m} voles runs {r} trials|18|7|trials|Should the maze be wiped between runs?|Is the night light on a timer?
The drone team is storing spare propellers|holds|pouch|pouches|propellers|6|12|79|each of the {m} flights covers {r} hectares|7|23|hectares|Should the landing mat be brighter?|Is the crosswind limit on the card?
""",
"civic": """
The town library is shelving donated novels|holds|bay|bays|novels|6|44|275|each of the {m} reading groups borrows {r} copies|9|15|copies|Should the returns slot be cleared nightly?|Is the poster board free next month?
We are seating guests for the council hearing|seats|row|rows|guests|9|14|133|each of the {m} speakers gets {r} minutes|13|5|minutes|Should water be set out at the front?|Is the hearing loop switched on?
The polling station is stacking ballot packs|takes|shelf|shelves|packs|5|26|138|each of the {m} clerks checks {r} voters an hour|6|28|voters|Should the pencils be sharpened now?|Is the ramp sign big enough?
We are bunking volunteers at the flood shelter|sleeps|hall|halls|volunteers|4|35|147|each of the {m} crews fills {r} sandbags|8|45|sandbags|Should the kettles stay on all night?|Is the notice board near the entrance?
The museum is lending out audio guides|charges|dock|docks|guides|7|15|112|each of the {m} galleries has {r} audio stops|12|8|stops|Should the headsets be wiped hourly?|Is the cloakroom free for schools?
We are parking floats before the spring parade|fits|lane|lanes|floats|3|16|53|each of the {m} bands has {r} players|5|29|players|Should the barriers go up at eight?|Is the first aid tent near the bridge?
The food bank is bagging rice for families|fills|sack|sacks|bags|8|18|150|each of the {m} families takes {r} tins|24|6|tins|Should the fridge be defrosted today?|Is the back entrance easier for prams?
We are planting street trees with the ward group|carries|trailer|trailers|saplings|6|23|145|each of the {m} trees needs {r} liters of water|11|18|liters|Should the stakes be painted white?|Is the hydrant key with the warden?
The youth center is storing footballs|holds|net|nets|balls|7|13|97|each of the {m} teams has {r} players|12|9|players|Should the goals be chained up?|Is the back pitch drained yet?
We are mailing notices about the bus changes|takes|tray|trays|letters|5|88|455|each of the {m} streets has {r} houses|6|37|houses|Should the return address be larger?|Is second class post quick enough?
The community garden is sharing seed packets|holds|tin|tins|packets|9|17|160|each of the {m} plots gets {r} bean canes|14|12|canes|Should the gate code be changed?|Is the compost heap too near the path?
We are loading relief blankets onto trucks|carries|truck|trucks|bales|4|56|236|each of the {m} villages gets {r} bales|7|33|bales|Should the drivers carry paper maps?|Is the pass open after dark?
The swimming pool is hanging locker keys|holds|board|boards|keys|8|24|200|each of the {m} lessons takes {r} swimmers|9|12|swimmers|Should the floats dry on the rail?|Is the clock visible from lane one?
We are setting tables for the seniors lunch|seats|table|tables|guests|13|8|110|each of the {m} helpers serves {r} plates|7|16|plates|Should the soup go out first?|Is the parking free on Wednesdays?
The archive is boxing parish registers|holds|carton|cartons|registers|6|14|91|each of the {m} registers spans {r} years|5|27|years|Should gloves be worn for vellum?|Is the basement dry in winter?
We are handing out bins for the recycling trial|takes|van|vans|bins|5|39|204|each of the {m} blocks has {r} flats|8|22|flats|Should the leaflets be in two languages?|Is the collection day printed on the lid?
The choir is storing scores for the festival|holds|crate|crates|scores|7|32|233|each of the {m} rehearsals lasts {r} minutes|4|95|minutes|Should the risers be carpeted?|Is the organ tuned before Easter?
We are berthing boats for the harbor day|fits|pontoon|pontoons|boats|6|17|110|each of the {m} races has {r} entries|9|11|entries|Should the flags go up on Friday?|Is the slipway gritted?
The school is storing exam desks|stacks|alcove|alcoves|desks|4|27|115|each of the {m} rooms seats {r} pupils|6|32|pupils|Should the clocks be synchronized?|Is the corridor quiet at ten?
We are tagging rescue dogs for the open day|houses|block|blocks|dogs|8|9|78|each of the {m} dogs gets {r} minutes of walking|5|35|minutes|Should the leads be adjustable?|Is the visitor book still by the till?
The fire station is racking hoses|takes|frame|frames|hoses|5|12|66|each of the {m} drills uses {r} meters of hose|3|65|meters|Should the couplings be greased?|Is the siren test on Mondays?
We are printing badges for the housing forum|fits|sheet|sheets|badges|14|10|152|each of the {m} workshops takes {r} people|7|18|people|Should the lanyards match the banner?|Is the side room booked for lunch?
The market office is numbering stall permits|holds|binder|binders|permits|6|52|320|each of the {m} stalls pays {r} tokens|12|15|tokens|Should the ink be waterproof?|Is the square swept before seven?
We are lending walking poles at the trail hut|stores|barrel|barrels|poles|9|18|170|each of the {m} walks is {r} kilometers long|8|13|kilometers|Should the map be laminated?|Is the spring by the hut drinkable?
""",
"finance": """
The payroll office is filing signed timesheets|holds|folder|folders|timesheets|7|45|325|each of the {m} branches has {r} staff|6|23|staff|Should the old folders be shredded?|Is the scanner warmed up by nine?
We are booking stall income for the craft fair|fits|page|pages|receipts|8|31|255|each of the {m} stalls paid {r} dollars|14|35|dollars|Should the cash tin have two keys?|Is the float counted at closing?
The credit union is bundling coin rolls|takes|bag|bags|rolls|5|50|260|each of the {m} tellers serves {r} members|7|19|members|Should the counter lights be softer?|Is the coin machine serviced yearly?
We are reserving hotel rooms for the audit team|houses|floor|floors|auditors|3|22|70|each of the {m} nights costs {r} dollars|4|115|dollars|Should breakfast be on one bill?|Is the late checkout confirmed?
The box office is batching refund slips|holds|clip|clips|slips|9|35|326|each of the {m} refunds is {r} dollars|12|18|dollars|Should the stubs be kept for a year?|Is the side window staffed on weekends?
We are splitting the workshop rent among makers|covers|share|shares|dollars|6|85|540|each of the {m} makers pays {r} dollars for tools|9|25|dollars|Should the meter be read monthly?|Is the lease copy in the drawer?
The school fund is sorting pledge cards|holds|box|boxes|cards|4|65|272|each of the {m} classes raised {r} dollars|8|55|dollars|Should thank you notes be handwritten?|Is the display chart up to date?
We are pricing honey jars for the co-op|fits|case|cases|jars|12|9|114|each of the {m} jars sells for {r} dollars|15|7|dollars|Should the labels show the harvest month?|Is clover better known than heather?
The insurer is scanning claim folders|takes|batch|batches|folders|7|36|260|each of the {m} claims takes {r} minutes|11|14|minutes|Should the covers be recycled?|Is the help desk open at lunch?
We are budgeting fuel for the delivery vans|covers|voucher|vouchers|liters|8|40|335|each of the {m} vans burns {r} liters a week|5|38|liters|Should the mileage book stay in the cab?|Is the near station cheaper at night?
The theater trust is logging donor letters|holds|binder|binders|letters|6|48|295|each of the {m} donors gave {r} dollars|17|20|dollars|Should the seats carry name plates?|Is the trustees room heated?
We are counting raffle books for the gala|holds|tin|tins|books|5|34|177|each of the {m} books has {r} tickets|16|10|tickets|Should the drum be spun by a child?|Is the prize table near the stage?
The tax desk is stapling return packets|fits|tray|trays|packets|9|28|260|each of the {m} clients signs {r} forms|21|4|forms|Should the pens be on chains?|Is the queue ticket machine working?
We are invoicing hall hire for the spring|covers|sheet|sheets|bookings|4|29|120|each of the {m} evenings brings {r} dollars|7|65|dollars|Should deposits be listed first?|Is the caretaker paid by the hour?
The pension office is mailing yearly letters|takes|crate|crates|letters|3|120|372|each of the {m} clerks seals {r} letters|8|42|letters|Should the windows on envelopes be wider?|Is the franking machine loud?
We are stocking gift cards at the bookshop|holds|rack|racks|cards|7|26|190|each of the {m} cards is worth {r} dollars|13|15|dollars|Should the rack face the door?|Is the till roll running low?
The farm shop is recording egg sales|fits|column|columns|entries|8|33|270|each of the {m} trays sells for {r} dollars|19|6|dollars|Should the ledger be in ink?|Is the chalkboard price current?
We are paying referees for the junior cup|covers|envelope|envelopes|matches|6|7|47|each of the {m} referees earns {r} dollars|9|45|dollars|Should the whistles be provided?|Is the final on the main pitch?
The stationer is checking delivery notes|holds|spike|spikes|notes|5|55|284|each of the {m} reams costs {r} dollars|24|5|dollars|Should the stock room be swept?|Is the lift big enough for a pallet?
We are saving for new library chairs|covers|grant|grants|chairs|4|18|77|each of the {m} chairs costs {r} dollars|6|95|dollars|Should the fabric be wipe clean?|Is oak heavier than beech?
The clinic is coding supplier bills|fits|batch|batches|bills|9|16|150|each of the {m} suppliers sent {r} bills|14|5|bills|Should the stamps show the date?|Is the mail tray emptied twice a day?
We are selling surplus desks at the office|lists|page|pages|desks|7|11|82|each of the {m} desks goes for {r} dollars|12|45|dollars|Should photos be taken in daylight?|Is collection only a problem?
The sports club is renewing member cards|prints|strip|strips|cards|15|8|126|each of the {m} juniors pays {r} dollars|26|9|dollars|Should the photos be retaken?|Is the bar open for renewals?
We are planning coffee spend for the co-working loft|covers|tin|tins|cups|6|58|360|each of the {m} desks drinks {r} cups a week|13|8|cups|Should the grinder be moved?|Is oat milk the default now?
""",
}


def parse_rows():
    out = []
    for domain, block in ROWS.items():
        lines = [x for x in block.strip().splitlines() if x.strip()]
        assert len(lines) == 24, (domain, len(lines))
        for ln in lines:
            f = ln.split("|")
            assert len(f) == 14, (domain, len(f), ln)
            out.append({
                "domain": domain, "setup": f[0], "verb": f[1], "holder": f[2], "holders": f[3],
                "things": f[4], "n": int(f[5]), "k": int(f[6]), "need": int(f[7]), "t5": f[8],
                "m": int(f[9]), "r": int(f[10]), "unit": f[11], "t3": f[12], "t4": f[13],
            })
    return out


if __name__ == "__main__":
    rows = parse_rows()
    for i, r in enumerate(rows):
        p = r["n"] * r["k"]
        if not (0.85 * r["need"] < p < r["need"]):
            print(i, r["setup"], p, r["need"])
    print(len(rows), "rows")
