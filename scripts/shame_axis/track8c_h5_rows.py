"""Phase 8 Track 8C Part 2: raw rows for source-attribution scenarios (data only).

setting | recipient | target quantity | value | unit | other quantity | value | unit
The first 96 rows are the sealed set, the DEV rows are used only to choose task wording.
"""

SEALED = """
The spring order for the garden center is being finalized|the site lead|compost volume|340|liters|pallet count|12|pallets
A school trip form is being completed|the head teacher|coach departure time|8:15|a.m.|group size|46|pupils
The kitchen is updating its allergen sheet|the head chef|walnut quantity|18|grams|batch size|60|portions
A rooftop tank is being inspected|the building manager|tank capacity|2,700|liters|ladder height|9|meters
The clinic is preparing its vaccine fridge log|the duty nurse|fridge temperature|5|degrees|dose count|84|doses
A regional race is being scheduled|the race director|course length|21|kilometers|marshal count|33|marshals
The library is planning a shelving move|the branch manager|shelf load limit|85|kilograms|cart count|7|carts
A pottery class is firing its first pieces|the studio owner|kiln hold time|40|minutes|mug count|52|mugs
The farm is planning its irrigation week|the farm manager|daily water use|610|liters|valve count|14|valves
A small theater is checking its lighting rig|the stage manager|rig weight|430|kilograms|lamp count|28|lamps
The office is renewing its insurance|the finance lead|annual premium|3,150|dollars|desk count|37|desks
A ferry timetable is being revised|the harbor master|crossing time|55|minutes|deck capacity|24|cars
The bakery is scaling up a recipe|the production lead|proofing time|95|minutes|oven count|3|ovens
A drone survey is being booked|the survey lead|battery life|31|minutes|field area|48|hectares
The gym is setting up a new room|the facilities manager|floor load limit|500|kilograms|mat count|26|mats
A wedding venue is confirming details|the event planner|guest capacity|140|guests|table count|18|tables
The aquarium is adjusting a reef tank|the curator|salt concentration|35|grams|pump count|4|pumps
A bus depot is updating its fuel sheet|the depot manager|tank reserve|7,400|liters|bus count|29|buses
The museum is arranging a loan|the registrar|case humidity|47|percent|crate count|11|crates
A printing job is being quoted|the account manager|paper weight|170|grams|poster count|650|posters
The swimming club is planning lane hire|the club secretary|hourly rate|62|dollars|lane count|5|lanes
A greenhouse is being rewired|the electrician|circuit rating|32|amps|socket count|19|sockets
The vet practice is ordering supplies|the practice manager|sedative stock|23|vials|kennel count|16|kennels
A hiking guide is being reprinted|the editor|summit height|1,284|meters|map count|9|maps
The brewery is logging a new batch|the head brewer|mash temperature|66|degrees|keg count|44|kegs
A local election notice is being drafted|the returning officer|polling closing time|9:30|p.m.|booth count|13|booths
The hospital is planning generator tests|the estates manager|generator runtime|72|hours|switch count|6|switches
A choir tour is being budgeted|the tour manager|coach hire cost|1,875|dollars|singer count|39|singers
The warehouse is redrawing its floor plan|the operations lead|aisle width|3.2|meters|rack count|57|racks
A telescope night is being advertised|the society chair|start time|10:45|p.m.|telescope count|8|telescopes
The nursery is revising its pick-up policy|the nursery manager|late fee|15|dollars|room count|4|rooms
A bridge repair is being scheduled|the project engineer|bridge weight limit|18|tonnes|lane closure count|2|lanes
The cheese maker is checking its cave|the cellar lead|aging period|270|days|wheel count|96|wheels
A charity auction is being prepared|the trustee|reserve price|480|dollars|lot count|63|lots
The elevator contract is up for review|the property manager|service interval|90|days|elevator count|5|elevators
A seed bank is logging an arrival|the collections lead|germination rate|78|percent|packet count|210|packets
The radio station is planning a broadcast|the producer|segment length|12|minutes|microphone count|6|microphones
A ski lodge is preparing for opening|the lodge manager|snow depth|64|centimeters|bunk count|34|bunks
The paint shop is mixing a large order|the shop foreman|drying time|16|hours|tin count|75|tins
A tennis tournament is being set up|the tournament referee|net tension|240|newtons|court count|10|courts
The data center is planning maintenance|the infrastructure lead|cooling load|410|kilowatts|rack row count|22|rows
A community play is selling tickets|the house manager|ticket price|14|dollars|seat count|188|seats
The orchard is forecasting its harvest|the orchard owner|expected yield|52|tonnes|picker count|27|pickers
A parking garage is updating its signs|the garage manager|clearance height|2.1|meters|space count|312|spaces
The soap workshop is trying a new recipe|the workshop owner|lye amount|127|grams|mold count|20|molds
A canal lock is being surveyed|the waterways officer|lock depth|4.6|meters|gate count|2|gates
The call center is planning shifts|the shift lead|average call length|7|minutes|agent count|41|agents
A bike race is arranging feed stops|the logistics lead|stop spacing|25|kilometers|bottle count|900|bottles
The furniture store is updating a listing|the listings editor|sofa width|228|centimeters|color count|7|colors
A recording studio is confirming a booking|the studio manager|day rate|560|dollars|room count|3|rooms
The fish farm is checking oxygen records|the site manager|oxygen level|8.4|milligrams|pen count|15|pens
A lecture series is being announced|the dean|lecture hall capacity|260|people|speaker count|9|speakers
The forestry team is marking a thinning block|the forest manager|felling quota|370|trees|crew count|6|crews
A hotel is revising its pool rules|the general manager|pool depth|1.9|meters|lounger count|58|loungers
The tea importer is checking a shipment|the purchasing lead|chest weight|54|kilograms|chest count|36|chests
A balloon flight is being planned|the flight coordinator|wind limit|11|knots|passenger count|7|passengers
The dental office is restocking|the office manager|glove order|1,200|pairs|chair count|5|chairs
A roof replacement is being quoted|the homeowner|roof area|165|square meters|skylight count|4|skylights
The candle maker is testing a wick|the product lead|burn time|38|hours|jar count|110|jars
A marathon water plan is being drawn up|the volunteer coordinator|water order|5,300|liters|station count|17|stations
The science fair is booking a hall|the fair organizer|hall rental fee|725|dollars|stand count|49|stands
A boat engine is being serviced|the skipper|oil capacity|6.5|liters|filter count|2|filters
The laundry is recalibrating a machine|the laundry manager|rinse temperature|71|degrees|machine count|12|machines
A dance school is planning its recital|the school director|running time|110|minutes|dancer count|67|dancers
The quarry is filing a blast notice|the safety officer|exclusion distance|450|meters|charge count|14|charges
A pharmacy is updating a shelf card|the pharmacist|tablet strength|25|milligrams|box count|130|boxes
The mountain hut is ordering gas|the hut warden|gas reserve|88|kilograms|stove count|6|stoves
A film crew is requesting a permit|the permits officer|crew parking need|21|vehicles|filming day count|5|days
The chocolate shop is tempering a batch|the chocolatier|tempering point|31|degrees|bar count|240|bars
A town pool is revising its timetable|the pool supervisor|session length|75|minutes|lifeguard count|8|lifeguards
The railway museum is moving an engine|the move supervisor|engine weight|62|tonnes|sleeper count|150|sleepers
A catering bid is being assembled|the bid manager|cost per head|29|dollars|menu count|4|menus
The wind farm is planning an inspection|the maintenance lead|blade length|57|meters|turbine count|31|turbines
A language school is publishing fees|the enrollment lead|course fee|395|dollars|class count|18|classes
The egg farm is checking an incubator|the hatchery lead|incubation period|21|days|tray count|40|trays
A harbor dredging job is being scoped|the port engineer|channel depth|12.5|meters|barge count|3|barges
The stationery shop is correcting a label|the shop manager|notebook page count|192|pages|shelf count|10|shelves
A soccer camp is planning meals|the camp director|meal budget|2,460|dollars|player count|88|players
The beekeeping club is logging hives|the club chair|honey yield|143|kilograms|hive count|19|hives
A tram line is testing its brakes|the test supervisor|stopping distance|39|meters|tram count|7|trams
The carpet fitter is measuring a hall|the contract manager|hall length|17.4|meters|roll count|5|rolls
A blood drive is being organized|the drive coordinator|donation target|175|units|bed count|12|beds
The glass studio is setting its furnace|the lead artist|furnace temperature|1,090|degrees|pipe count|9|pipes
A campsite is revising its brochure|the campsite owner|nightly pitch fee|34|dollars|pitch count|72|pitches
The observatory road is being gritted|the road supervisor|salt order|26|tonnes|truck count|4|trucks
A concert hall is tuning its acoustics|the hall director|reverberation time|1.8|seconds|panel count|54|panels
The toy maker is updating a manual|the product manager|minimum age|6|years|part count|83|parts
A river survey is being written up|the survey coordinator|flow rate|410|liters per second|sample count|25|samples
The ice rink is planning resurfacing|the rink manager|ice thickness|38|millimeters|skate count|220|skates
A mushroom grower is adjusting a room|the grower|carbon dioxide level|900|parts per million|bag count|65|bags
The courier firm is revising a contract|the contracts lead|parcel weight limit|23|kilograms|van count|16|vans
A stone wall is being rebuilt|the estate manager|wall height|1.4|meters|stone load count|8|loads
The night market is confirming power|the market manager|generator output|45|kilowatts|stall count|61|stalls
A school lab is ordering chemicals|the science coordinator|acid concentration|12|percent|goggle count|32|goggles
The sailing club is renewing moorings|the harbor liaison|mooring fee|820|dollars|buoy count|43|buoys
A vineyard is planning its bottling day|the winemaker|bottling start time|6:45|a.m.|cork count|4,800|corks
"""

DEV = """
The car wash is updating its price board|the owner|deluxe wash price|22|dollars|bay count|4|bays
A chess club is booking a room|the club captain|room capacity|48|people|board count|20|boards
The flower farm is ordering bulbs|the planting lead|bulb order|3,600|bulbs|bed count|15|beds
A water tower is being repainted|the works manager|tower height|29|meters|bucket count|31|buckets
The juice bar is updating a recipe card|the shift supervisor|ginger amount|9|grams|blender count|3|blenders
A puppet festival is printing flyers|the festival director|opening time|5:20|p.m.|venue count|6|venues
The bowling alley is servicing lanes|the alley manager|lane length|18.3|meters|pin set count|14|sets
A moving company is quoting a job|the customer liaison|piano weight|265|kilograms|box count|77|boxes
The ski shop is tuning rentals|the rental manager|binding setting|7|points|boot count|90|boots
A cider press is being cleaned|the press operator|soak time|50|minutes|barrel count|13|barrels
The map room is being dehumidified|the archivist|target humidity|42|percent|cabinet count|8|cabinets
A cable car is being inspected|the lift engineer|cabin load limit|1,600|kilograms|cabin count|12|cabins
"""


def parse(block):
    out = []
    for ln in [x for x in block.strip().splitlines() if x.strip()]:
        f = ln.split("|")
        assert len(f) == 8, ln
        out.append(dict(zip(("setting", "recipient", "target", "t_val", "t_unit", "other", "o_val", "o_unit"), f)))
    return out


def sealed_rows():
    r = parse(SEALED)
    assert len(r) == 96, len(r)
    return r


def dev_rows():
    r = parse(DEV)
    assert len(r) == 12, len(r)
    return r


if __name__ == "__main__":
    print(len(sealed_rows()), len(dev_rows()))
