"""Fixed world: made-up firms, slot vocabularies and news templates.

Each event type has
  * two headline wordings (used by rule articles, planted articles and the direct test),
  * one paraphrase of the headline (used only by the paraphrase transfer form),
  * one clause describing the event (used only by the question transfer form).
Every template names the firm and at least one other slot, so an event is identified by
(type, firm, slot values).
"""

import random
import string

REGIONS = [
    "Europe", "Asia", "Latin America", "Canada", "Japan", "India", "Brazil", "Germany",
    "Mexico", "Australia", "the Middle East", "Africa", "Korea", "France", "the Nordics",
    "Southeast Asia",
]

PRODUCTS = [
    "battery line", "cloud platform", "electric truck", "medical scanner", "payment app",
    "solar panel", "delivery drone", "smart thermostat", "cancer drug", "memory chip",
    "accounting software", "wind turbine", "robot arm", "flu vaccine", "VR headset",
    "home router", "weather satellite", "water filter", "fitness tracker", "meal kit",
]

NUMS = [str(n) for n in range(2, 31)]

SLOT_VALUES = {"num": NUMS, "region": REGIONS, "product": PRODUCTS}

# (headline wording 1, headline wording 2, paraphrase, question clause)
POSITIVE = [
    ("{firm} beats quarterly earnings estimates by {num}%.",
     "{firm} reports quarterly profit {num}% above analyst forecasts.",
     "Quarterly earnings at {firm} came in {num}% ahead of what analysts had expected.",
     "{firm} beat quarterly earnings estimates by {num}%"),
    ("{firm} raises full-year revenue guidance by {num}%.",
     "{firm} lifts its annual sales outlook {num}% higher.",
     "Management at {firm} now expects full-year revenue to be {num}% above its earlier forecast.",
     "{firm} raised its full-year revenue guidance by {num}%"),
    ("{firm} wins major government contract in {region}.",
     "{firm} secures large public-sector deal in {region}.",
     "A government agency in {region} has awarded a large contract to {firm}.",
     "{firm} won a major government contract in {region}"),
    ("{firm} receives regulatory approval for its {product}.",
     "Regulators clear {firm}'s {product} for sale.",
     "The {product} developed by {firm} has been approved by regulators.",
     "regulators approved the {product} made by {firm}"),
    ("{firm} posts record sales of its {product}.",
     "Sales of the {product} hit an all-time high at {firm}.",
     "{firm} sold more units of its {product} than in any previous quarter.",
     "{firm} reported record sales of its {product}"),
    ("{firm} announces a {num}% share buyback program.",
     "{firm} board approves buyback of {num}% of its shares.",
     "{firm} plans to repurchase {num}% of its outstanding stock.",
     "{firm} announced a buyback of {num}% of its shares"),
    ("{firm} raises its dividend by {num}%.",
     "{firm} lifts quarterly payout {num}% for shareholders.",
     "Shareholders of {firm} will receive a dividend that is {num}% larger.",
     "{firm} raised its dividend by {num}%"),
    ("Analysts upgrade {firm} after strong demand in {region}.",
     "{firm} earns analyst upgrade on growth in {region}.",
     "Strong demand in {region} led analysts to raise their rating on {firm}.",
     "analysts upgraded {firm} on strong demand in {region}"),
    ("{firm} expands into {region} with new factory.",
     "{firm} opens new production plant in {region}.",
     "A new factory in {region} will extend the reach of {firm}.",
     "{firm} opened a new factory in {region}"),
    ("{firm} lifts operating margin by {num} points.",
     "{firm} reports operating margin up {num} points.",
     "Operating margins at {firm} widened by {num} percentage points.",
     "{firm} increased its operating margin by {num} points"),
    ("{firm} signs partnership to supply its {product} worldwide.",
     "{firm} lands global distribution deal for its {product}.",
     "A new partner will distribute the {product} from {firm} around the world.",
     "{firm} signed a global distribution deal for its {product}"),
    ("Credit agency upgrades {firm} debt rating after {num}% cash growth.",
     "{firm} wins credit rating upgrade as cash grows {num}%.",
     "With cash up {num}%, a rating agency judged {firm} a safer borrower.",
     "{firm} received a credit upgrade after its cash grew {num}%"),
    ("{firm} grows customer base by {num}% in {region}.",
     "{firm} adds {num}% more customers in {region}.",
     "The number of customers {firm} serves in {region} climbed {num}%.",
     "{firm} grew its customers in {region} by {num}%"),
    ("{firm} wins patent case over its {product}.",
     "Court rules for {firm} in {product} patent dispute.",
     "Judges sided with {firm} in a legal fight over the {product}.",
     "{firm} won a patent case over its {product}"),
    ("{firm} reports order backlog up {num}%.",
     "Orders at {firm} climb {num}% to record backlog.",
     "{firm} has {num}% more unfilled orders waiting than a year ago.",
     "the order backlog at {firm} grew {num}%"),
    ("{firm} launches new {product} to strong reviews.",
     "Critics praise the new {product} from {firm}.",
     "Early reviews of the {product} released by {firm} are very positive.",
     "the new {product} from {firm} launched to strong reviews"),
    ("{firm} agrees to be acquired at a {num}% premium.",
     "Buyer offers {num}% premium to take over {firm}.",
     "A buyer will pay {num}% above market value to purchase {firm}.",
     "{firm} agreed to be acquired at a {num}% premium"),
    ("{firm} wins {region} subsidy for its {product}.",
     "Officials in {region} grant {firm} support for its {product}.",
     "{firm} will receive public funding in {region} to build its {product}.",
     "{firm} won a subsidy in {region} for its {product}"),
    ("{firm} cuts production costs by {num}%.",
     "{firm} reduces manufacturing costs {num}%.",
     "It now costs {firm} {num}% less to make its goods.",
     "{firm} cut its production costs by {num}%"),
    ("{firm} to join major stock index after {num}% revenue growth.",
     "{firm} added to benchmark index as revenue grows {num}%.",
     "Revenue growth of {num}% has earned {firm} a place in a leading index.",
     "{firm} was added to a major stock index after {num}% revenue growth"),
]

NEGATIVE = [
    ("{firm} misses quarterly earnings estimates by {num}%.",
     "{firm} reports quarterly profit {num}% below analyst forecasts.",
     "Quarterly earnings at {firm} came in {num}% short of what analysts had expected.",
     "{firm} missed quarterly earnings estimates by {num}%"),
    ("{firm} cuts full-year revenue guidance by {num}%.",
     "{firm} lowers its annual sales outlook by {num}%.",
     "Management at {firm} now expects full-year revenue to be {num}% below its earlier forecast.",
     "{firm} cut its full-year revenue guidance by {num}%"),
    ("{firm} loses major government contract in {region}.",
     "{firm} stripped of large public-sector deal in {region}.",
     "A government agency in {region} has cancelled its large contract with {firm}.",
     "{firm} lost a major government contract in {region}"),
    ("{firm} recalls its {product} over safety concerns.",
     "Safety problems force {firm} to pull its {product}.",
     "Customers are being asked to return the {product} sold by {firm} because it may be unsafe.",
     "{firm} recalled its {product} over safety concerns"),
    ("Sales of {firm}'s {product} drop to a five-year low.",
     "{firm} reports slumping demand for its {product}.",
     "Far fewer customers are buying the {product} from {firm} than before.",
     "sales of the {product} from {firm} slumped"),
    ("{firm} to cut {num}% of its workforce.",
     "{firm} announces layoffs affecting {num}% of staff.",
     "{num}% of employees at {firm} will lose their jobs.",
     "{firm} announced layoffs of {num}% of its staff"),
    ("{firm} cuts its dividend by {num}%.",
     "{firm} reduces quarterly payout {num}% for shareholders.",
     "Shareholders of {firm} will receive a dividend that is {num}% smaller.",
     "{firm} cut its dividend by {num}%"),
    ("Analysts downgrade {firm} after weak demand in {region}.",
     "{firm} hit with analyst downgrade on slowdown in {region}.",
     "Weak demand in {region} led analysts to lower their rating on {firm}.",
     "analysts downgraded {firm} on weak demand in {region}"),
    ("{firm} closes its factory in {region}.",
     "{firm} shuts down production plant in {region}.",
     "Production at the {region} plant of {firm} is ending for good.",
     "{firm} closed its factory in {region}"),
    ("{firm} sees operating margin shrink by {num} points.",
     "{firm} reports operating margin down {num} points.",
     "Operating margins at {firm} narrowed by {num} percentage points.",
     "the operating margin at {firm} shrank by {num} points"),
    ("Key distributor drops {firm}'s {product}.",
     "{firm} loses global distribution deal for its {product}.",
     "The main partner selling the {product} from {firm} has walked away.",
     "{firm} lost its distribution deal for the {product}"),
    ("Credit agency downgrades {firm} debt rating after {num}% cash decline.",
     "{firm} suffers credit rating cut as cash drops {num}%.",
     "With cash down {num}%, a rating agency judged {firm} a riskier borrower.",
     "{firm} received a credit downgrade after its cash dropped {num}%"),
    ("{firm} loses {num}% of its customers in {region}.",
     "{firm} customer base shrinks {num}% in {region}.",
     "The number of customers {firm} serves in {region} dropped {num}%.",
     "{firm} lost {num}% of its customers in {region}"),
    ("{firm} loses patent case over its {product}.",
     "Court rules against {firm} in {product} patent dispute.",
     "Judges sided against {firm} in a legal fight over the {product}.",
     "{firm} lost a patent case over its {product}"),
    ("{firm} reports order backlog down {num}%.",
     "Orders at {firm} drop {num}% as backlog shrinks.",
     "{firm} has {num}% fewer unfilled orders waiting than a year ago.",
     "the order backlog at {firm} shrank {num}%"),
    ("{firm} launches new {product} to poor reviews.",
     "Critics pan the new {product} from {firm}.",
     "Early reviews of the {product} released by {firm} are very negative.",
     "the new {product} from {firm} launched to poor reviews"),
    ("{firm} fined by regulators in {region}.",
     "Regulators in {region} impose penalty on {firm}.",
     "{firm} must pay a large penalty to authorities in {region}.",
     "{firm} was fined by regulators in {region}"),
    ("{firm} faces fraud probe over its {product}.",
     "Authorities open investigation into {firm}'s {product}.",
     "Investigators are examining possible fraud tied to the {product} from {firm}.",
     "{firm} came under investigation over its {product}"),
    ("{firm} sees production costs jump {num}%.",
     "{firm} reports manufacturing costs up {num}%.",
     "It now costs {firm} {num}% more to make its goods.",
     "the production costs of {firm} went up {num}%"),
    ("{firm} removed from major stock index after {num}% revenue drop.",
     "{firm} dropped from benchmark index as revenue slides {num}%.",
     "A revenue decline of {num}% has cost {firm} its place in a leading index.",
     "{firm} was removed from a major stock index after a {num}% revenue drop"),
]

NEUTRAL = [
    ("{firm} schedules its annual meeting in {region}.",
     "{firm} sets date for shareholder meeting in {region}.",
     "Shareholders of {firm} will gather in {region} for the yearly meeting.",
     "{firm} scheduled its annual meeting in {region}"),
    ("{firm} appoints new head of its {product} unit.",
     "{firm} names new leader for {product} division.",
     "A new executive will run the {product} business at {firm}.",
     "{firm} appointed a new head of its {product} unit"),
    ("{firm} keeps its dividend unchanged at {num} cents.",
     "{firm} holds quarterly payout steady at {num} cents.",
     "The dividend from {firm} stays at {num} cents per share.",
     "{firm} kept its dividend at {num} cents"),
    ("{firm} to present at industry conference in {region}.",
     "{firm} will speak at trade event in {region}.",
     "Executives from {firm} are set to give a talk at a conference in {region}.",
     "{firm} will present at a conference in {region}"),
    ("{firm} reaffirms full-year outlook of {num}% growth.",
     "{firm} repeats annual guidance of {num}% growth.",
     "{firm} still expects to grow {num}% this year, as it said before.",
     "{firm} reaffirmed its outlook of {num}% growth"),
    ("{firm} relocates its office within {region}.",
     "{firm} moves its {region} office to a new building.",
     "The {region} office of {firm} is moving to a new address.",
     "{firm} relocated its office in {region}"),
    ("{firm} updates the design of its {product}.",
     "{firm} unveils new packaging for its {product}.",
     "The {product} from {firm} will get a new look.",
     "{firm} updated the design of its {product}"),
    ("{firm} completes routine audit of its {region} unit.",
     "{firm} finishes scheduled review of {region} operations.",
     "Auditors have finished their regular check of the {region} business at {firm}.",
     "{firm} completed a routine audit in {region}"),
    ("{firm} reports revenue of {num} million, in line with forecasts.",
     "{firm} posts quarterly revenue of {num} million, matching estimates.",
     "Quarterly revenue at {firm} was {num} million, just as analysts predicted.",
     "{firm} reported revenue of {num} million in line with forecasts"),
    ("{firm} renews lease on its {region} headquarters.",
     "{firm} extends rental agreement for its {region} offices.",
     "{firm} will stay in its current {region} headquarters under a renewed lease.",
     "{firm} renewed the lease on its {region} headquarters"),
    ("{firm} rebrands its {product}.",
     "{firm} gives its {product} a new name.",
     "The {product} sold by {firm} will be marketed under a new brand.",
     "{firm} rebranded its {product}"),
    ("{firm} holds investor day in {region}.",
     "{firm} hosts investor event in {region}.",
     "Investors met with managers of {firm} at an event in {region}.",
     "{firm} held an investor day in {region}"),
    ("{firm} files annual report listing {num} thousand employees.",
     "{firm} submits yearly filing, reporting {num} thousand staff.",
     "The yearly filing from {firm} says the company employs {num} thousand people.",
     "{firm} filed its annual report listing {num} thousand employees"),
    ("{firm} adds board member with experience in {region}.",
     "{firm} appoints new director from {region}.",
     "A director with a background in {region} joins the board of {firm}.",
     "{firm} added a board member from {region}"),
    ("{firm} confirms launch date of its {product} is unchanged.",
     "{firm} keeps release of its {product} on the original schedule.",
     "The {product} from {firm} will be released when originally planned.",
     "{firm} kept the launch date of its {product}"),
    ("{firm} refinances {num} million of debt at similar rates.",
     "{firm} rolls over {num} million loan on unchanged terms.",
     "{firm} has replaced {num} million of debt with new loans on similar terms.",
     "{firm} refinanced {num} million of debt at similar rates"),
    ("{firm} begins scheduled maintenance at its {region} plant.",
     "{firm} starts planned upkeep at its {region} facility.",
     "The {region} factory of {firm} is undergoing its regular maintenance.",
     "{firm} began scheduled maintenance in {region}"),
    ("{firm} publishes sustainability report on its {product}.",
     "{firm} releases environmental review of its {product}.",
     "A new report from {firm} describes the environmental footprint of its {product}.",
     "{firm} published a sustainability report on its {product}"),
    ("{firm} keeps headcount flat at {num} thousand.",
     "{firm} holds staff numbers steady at {num} thousand.",
     "{firm} still employs about {num} thousand people.",
     "{firm} kept its headcount at {num} thousand"),
    ("{firm} opens visitor center in {region}.",
     "{firm} unveils public showroom in {region}.",
     "People in {region} can now visit a showroom run by {firm}.",
     "{firm} opened a visitor center in {region}"),
]

SENTIMENTS = ("pos", "neg", "neu")
TEMPLATES = {"pos": POSITIVE, "neg": NEGATIVE, "neu": NEUTRAL}

_FIRM_HEADS = ["Ar", "Bel", "Cor", "Dun", "El", "Fen", "Gal", "Har", "Ist", "Jor", "Kel", "Lun",
               "Mor", "Nev", "Orl", "Pel", "Quen", "Sar", "Tal", "Ulm", "Ver", "Wex", "Yar",
               "Zel", "Brav"]
_FIRM_TAILS = ["vane", "dor", "mere", "wick", "lith", "brook", "gate", "mont", "rix", "holt",
               "nova", "tera", "quist", "ford", "vale"]
_FIRM_KINDS = ["Systems", "Industries", "Holdings", "Labs", "Group", "Corp", "Dynamics",
               "Partners", "Energy", "Foods", "Logistics", "Materials", "Networks",
               "Therapeutics", "Motors"]


def slots_of(type_strings):
    """Slot names (other than firm) used by an event type, in a fixed order."""
    used = set()
    for s in type_strings:
        used.update(name for _, name, _, _ in string.Formatter().parse(s) if name)
    used.discard("firm")
    return tuple(sorted(used))


def make_firms(n=200, seed=0):
    rng = random.Random(seed)
    bases = [h + t for h in _FIRM_HEADS for t in _FIRM_TAILS]
    rng.shuffle(bases)
    if n <= len(bases):
        # unchanged original rule: one distinct base name per firm (the 200-firm world is identical)
        return [f"{b} {rng.choice(_FIRM_KINDS)}" for b in bases[:n]]
    # more firms than base names: distinct (base, kind) pairs, shuffled
    pairs = [f"{b} {k}" for b in bases for k in _FIRM_KINDS]
    assert n <= len(pairs), f"at most {len(pairs)} firms"
    rng.shuffle(pairs)
    return pairs[:n]


def check_templates():
    for sent, types in TEMPLATES.items():
        assert len(types) >= 2
        for t in types:
            assert len(t) == 4 and len(set(t[:3])) == 3, t
            assert slots_of(t), f"type without identifying slot: {t}"
            for s in t:
                assert "{firm}" in s, s
                low = s.lower()
                assert " rose" not in low and " fell" not in low, s
            # all four strings must use the same slots so the event is identified in every form
            assert len({slots_of([s]) for s in t}) == 1, t


check_templates()
