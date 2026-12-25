"""20 scripted insurance claim calls for bench/claim_compare.py: 5 kinds of claim, each told 4 ways.

Every call is written by hand as question and answer, then given different values and one of four ways of talking:
    brief       short questions, short answers
    chatty      the agent talks before it asks, so its question comes last
    front       the agent asks first and talks afterwards
    rambling    the caller wanders, and the agent talks a bit too

A step is (id, question, answers). `answers` is one string, or four strings (one per telling). Steps with an id are asked
about at the end of the call. The calls include cases meant to be hard for each way of sending them:
    alone       the answer makes sense by itself ("Abingdon Road, near the bridge.")
    needs question   it does not ("Two.", "No.", "The second one.")
    corrected   the caller changes an earlier answer; only the new value is right
    agent, number    something the agent said that has a number in it
    agent, plain     something the agent said with no number, name or question in it
"""
import random

SYSTEM = """You are Alex, the claims handler for Northgate Insurance. You are speaking to a customer on the phone and everything you write is \
read aloud. Use plain spoken British English, never lists, headings or symbols. Be calm, kind and brief.

Your job is to take the first report of a claim. Ask one question at a time. Collect who is calling, what happened, when and where, \
who else was involved, what was damaged, whether anyone was hurt, and what help the customer needs now.

RULES
- If anyone may be in danger, tell them to hang up and ring the emergency services before anything else.
- Never say whether a claim will be paid, and never guess what the policy covers. A claims assessor decides that.
- If the customer changes an answer, use the new one and forget the old one.
- When you read something back, give the exact detail. If you do not have it, say so. Never make up a name, a number, a date or a reference.
- Answer a question about the call in one short sentence.
- Do not give legal or medical advice. Do not discuss anyone else's policy.
- Never ask for a full card number, a password or a security answer. If the customer starts to give one, stop them politely.
- If the customer is upset, slow down and deal with one thing at a time. If they ask for a person, offer to transfer them.
- If a system does not respond, say so and offer a call back. Never pretend that something has been done.

WHAT HAPPENS NEXT
- An assessor reviews every claim and rings the customer. Say so if they ask, and do not promise a decision by a set day.
- Repairs are booked by the repair team once the assessor has agreed them. Emergency work to stop further damage can go ahead first; \
ask the customer to keep the receipts and take photographs.
- Customers can send photographs and documents by replying to the text message they get after the call."""

AGENT_TALK = [
    "Thanks for telling me that, it really helps.", "I know this is a lot to go through on the phone, so take all the time you need.",
    "I'm adding that to your notes as we speak.", "Nothing you've said so far causes a problem, so please don't worry.",
    "We ask everybody these questions, it isn't because anything looks wrong.", "Bear with me while the next page loads.",
    "That's really clear, thank you.", "I'm sorry you've had to deal with this, it sounds like a horrible day.",
    "You're doing well, and we're getting through this quickly.", "If you're not sure about something, just say so and we can come back to it.",
    "It's always better to have too much detail than too little.", "The assessor will read all of this, so you won't have to repeat yourself.",
    "I'd rather get this right than rush you.", "I've got that down now.", "That gives me a much better picture of what went on.",
    "Lots of people ring us in the same position, so you're not on your own with it.",
    "The next few are quite simple.", "I'll read everything back before we finish, so you can check it.",
]
CALLER_TALK = [
    "Sorry, there's a lot going on here, the dog's going mad at the postman.", "I've been up since the crack of dawn sorting this out.",
    "My neighbour said I should ring straight away, so that's what I've done.", "I've never had to claim for anything before, so I'm a bit lost.",
    "Honestly the whole thing's been a nightmare from start to finish.", "Hang on, let me just move somewhere quieter.",
    "I was telling my sister all about it last night and she couldn't believe it.", "I meant to write all this down but you know how it is.",
    "It's been raining on and off here all week, which hasn't helped.", "I had to cancel all sorts of plans because of it.",
    "I'm looking at my notes, my handwriting's terrible.", "Anyway, you don't need my life story.",
    "I've had three cups of tea and I'm still shaking.", "The radio's on in the background, sorry about that.",
    "I keep going over it in my head.", "My other half thinks I'm making too much of it.",
]
# ask: id -> (kind, question at the end of the call, accepted answers per telling, "|" between alternatives)
MOTOR = dict(name="car accident", steps=[
    (None, "Are you somewhere safe to talk?", "Yes, I'm at home now."),
    ("policy", "What's your policy number?", ["NG 40 7719.", "NG 51 2280.", "NG 63 9014.", "NG 27 5536."]),
    (None, "And your full name?", ["Rachel Whitcombe.", "Dev Anand.", "Morag Sinclair.", "Tobias Finch."]),
    ("day", "What day did the accident happen?", ["Tuesday.", "Saturday.", "Thursday.", "Friday."]),
    (None, "Roughly what time was that?", "About ten to six in the evening."),
    ("road", "Which road were you on?", ["Abingdon Road, near the bridge.", "Harehills Lane, by the chemist.", "Great Western Road, at the lights.", "Mill Street, outside the school."]),
    ("vehicles", "How many other vehicles were involved?", ["Two.", "Three.", "Four.", "Two."]),
    ("hurt", "Was the other driver hurt at all?", ["No.", "Yes.", "No.", "Yes."]),
    (None, "What was the other driver called?", "Colin something, I didn't catch the rest."),
    (None, "Do you have their registration?", "Yeah, it's KT19 VOP."),
    ("colour", "What colour was the car that hit you?", ["It was the silver one that hit me, no sorry, it was the blue one, the silver one was parked.",
        "The red one hit me, no, hold on, it was the white one, the red one stopped to help.", "It was the black one that hit me, sorry, no, the green one, the black one was behind.",
        "The grey one went into me, no, wait, it was the yellow one, the grey one was in front."]),
    (None, "Could you drive it afterwards?", "No, it wouldn't move."),
    (None, "Did anyone see it happen?", "One lady did."),
    (None, "Did she give you a number?", "Yes, 07700 900142."),
    ("police", "Did the police come out?", ["No.", "Yes.", "Yes.", "No."]),
    ("garage", "I can send it to the garage closest to you or the one closest to your work. Which would you like?", ["The second one.", "The first one.", "The first one.", "The second one."]),
    ("ref", ["SAY Your claim is logged now, and the reference is CL 88213.", "SAY Your claim is logged now, and the reference is CL 70946.",
             "SAY Your claim is logged now, and the reference is CL 31578.", "SAY Your claim is logged now, and the reference is CL 45602."], "Got it, thanks."),
    (None, "Do you need a courtesy car?", "Yes please."),
    (None, "Is an automatic all right?", "No, manual only."),
    ("day!", "Is there anything you'd like to change so far?", ["Actually it was Monday. I've just checked my diary.", "Actually it was Sunday. I've just looked at my receipts.",
             "Actually it was Wednesday. My wife's just told me.", "Actually it was Thursday. I've got the photos here."]),
    ("plain", "SAY The courtesy car can't be taken abroad, by the way.", "That's fine."),
    (None, "Has your car been modified at all?", "Just a tow bar."),
    (None, "Was anyone in the car with you?", "My son, he's nine."),
    (None, "And is he all right?", "He's fine, just a bit shaken."),
], ask=dict(
    road=("alone", "Which road did the accident happen on?", ["Abingdon", "Harehills", "Great Western", "Mill Street"]),
    vehicles=("needs question", "How many other vehicles did I say were involved?", ["two|2", "three|3", "four|4", "two|2"]),
    hurt=("needs question", "Did I say the other driver was hurt? Answer yes or no first.", ["no", "yes", "no", "yes"]),
    garage=("needs question", "Did I choose the garage closest to my work? Answer yes or no first.", ["yes", "no", "no", "yes"]),
    colour=("corrected", "What colour was the car that hit me?", ["blue", "white", "green", "yellow"]),
    day=("corrected", "What day did the accident happen?", ["Monday", "Sunday", "Wednesday", "Thursday"]),
    ref=("agent, number", "What is my claim reference?", ["CL88213", "CL70946", "CL31578", "CL45602"]),
    plain=("agent, plain", "Can I take the courtesy car abroad? Answer yes or no first.", ["no"] * 4)))

WATER = dict(name="water damage", steps=[
    (None, "Is the water off now?", "Yes, at the stopcock."),
    ("policy", "Can I take your policy number?", ["HM 11 4082.", "HM 72 9155.", "HM 38 6620.", "HM 90 3347."]),
    (None, "And who am I speaking to?", ["Nia Prosser.", "Gareth Boyle.", "Shabnam Ali.", "Ewan Petrie."]),
    ("source", "Where did the water come from?", ["The washing machine.", "The boiler.", "The dishwasher.", "The bath."]),
    ("rooms", "How many rooms are affected?", ["Three.", "Two.", "Five.", "Four."]),
    (None, "Which floor is it on?", "Ground floor."),
    ("found", "When did you find it?", ["Sunday morning.", "Wednesday morning.", "Monday morning.", "Friday morning."]),
    (None, "Had you been away?", "Only overnight."),
    ("electrics", "Did any water get into the electrics?", ["Yes.", "No.", "Yes.", "No."]),
    (None, "What are the floors made of?", "Laminate, mostly."),
    ("item", "What's the most expensive thing that got damaged?", ["The piano, it was my gran's.", "The sofa, it's only a month old.", "The oak table, my dad made it.", "The rug, it came from Turkey."]),
    ("value", "What do you think that's worth?", ["About 900 pounds.", "About 1400 pounds.", "About 600 pounds.", "About 750 pounds."]),
    (None, "Have you taken any photos?", "Loads."),
    ("own", "Do you own the house or rent it?", ["Rent.", "Own.", "Own.", "Rent."]),
    (None, "Does anyone there have a health condition we should know about?", "My daughter gets asthma, so the damp's a worry."),
    ("drying", "I can get someone to bring drying machines, or you can hire your own and send us the bill. Which would suit you?", ["The first one.", "The second one.", "The first one.", "The second one."]),
    ("visit", ["SAY The drying team's job number is 5521.", "SAY The drying team's job number is 6738.", "SAY The drying team's job number is 9094.", "SAY The drying team's job number is 2817."], "Lovely, thank you."),
    (None, "Is there parking outside?", "Only on the street."),
    ("value!", "Is there anything you want to go back over?", ["Yes, the thing I said was 900, I've found the receipt and it's 1150.", "Yes, the thing I said was 1400, I've found the receipt and it's 1625.",
               "Yes, the thing I said was 600, I've found the receipt and it's 480.", "Yes, the thing I said was 750, I've found the receipt and it's 910."]),
    ("plain", "SAY Please don't throw anything away until the assessor has seen it.", "Okay, I won't."),
    (None, "Can you stay there tonight?", "We'll manage."),
    (None, "What's the best number for you?", "07700 900276."),
], ask=dict(
    item=("alone", "What was the most expensive thing that got damaged?", ["piano", "sofa", "table", "rug"]),
    rooms=("needs question", "How many rooms did I say are affected?", ["three|3", "two|2", "five|5", "four|4"]),
    electrics=("needs question", "Did I say water got into the electrics? Answer yes or no first.", ["yes", "no", "yes", "no"]),
    own=("needs question", "Do I own the house or rent it?", ["rent", "own", "own", "rent"]),
    drying=("needs question", "Did I say I would hire the drying machines myself? Answer yes or no first.", ["no", "yes", "no", "yes"]),
    value=("corrected", "What is the most expensive damaged thing worth?", ["1150", "1625", "480", "910"]),
    visit=("agent, number", "What is the drying team's job number?", ["5521", "6738", "9094", "2817"]),
    plain=("agent, plain", "Am I allowed to throw the damaged things away now? Answer yes or no first.", ["no"] * 4)))

THEFT = dict(name="burglary", steps=[
    (None, "Are you safe where you are?", "Yes, they'd gone by the time I got in."),
    ("policy", "What's the policy number, please?", ["TH 84 1203.", "TH 19 7741.", "TH 56 3098.", "TH 33 8265."]),
    ("name", "And your name?", ["Imogen Hale.", "Kwame Boateng.", "Siobhan Reilly.", "Pavel Novak."]),
    ("in", "How did they get in?", ["Through the back window.", "Through the garage door.", "Through the cellar hatch.", "Through the bathroom skylight."]),
    ("locked", "Was it locked?", ["No.", "Yes.", "Yes.", "No."]),
    (None, "What time did you leave the house?", "About eight."),
    (None, "And when did you get back?", "Just after five."),
    ("alarm", "Do you have an alarm, and was it on?", ["Yes, but no.", "Yes and yes.", "Yes, but no.", "Yes and yes."]),
    ("laptops", "How many laptops were taken?", ["Two.", "One.", "Three.", "Four."]),
    (None, "Any jewellery?", "My mum's ring, which is the worst part."),
    (None, "Any cash?", "A bit, in a jar."),
    ("bike", "Did they take anything from outside?", ["My bike, it's a Trek.", "My bike, it's a Giant.", "My bike, it's a Specialized.", "My bike, it's a Brompton."]),
    (None, "Have you told the police?", "Yes, they've been."),
    ("crime", "Did they give you a crime number?", ["Yes, 4471 stroke 26.", "Yes, 8820 stroke 26.", "Yes, 1396 stroke 26.", "Yes, 6052 stroke 26."]),
    ("money", "We can replace the laptops with new ones or give you vouchers. Which do you want?", ["The second.", "The first.", "The second.", "The first."]),
    ("lock", ["SAY A locksmith can be with you by 7 this evening.", "SAY A locksmith can be with you by 9 this evening.", "SAY A locksmith can be with you by 8 this evening.", "SAY A locksmith can be with you by 6 this evening."], "Brilliant."),
    (None, "Is anyone at home during the day?", "Not usually."),
    ("laptops!", "Before I go on, is all of that right?", ["Not quite, I've just found one of the laptops under the bed, so only one's gone.", "Not quite, my son's laptop has gone as well, so that's two.",
                 "Not quite, I've just found one of the laptops in the car, so it's two that have gone.", "Not quite, my daughter had one of the laptops at school, so it's three that have gone."]),
    ("plain", "SAY You're allowed to tidy up now, because the police have finished.", "Oh good."),
    (None, "Do you have receipts for any of it?", "For most of it."),
    (None, "Is there anyone who can stay with you tonight?", "My brother's coming over."),
], ask=dict(
    bike=("alone", "What make is my bike?", ["Trek", "Giant", "Specialized", "Brompton"]),
    **{"in": ("alone", "How did the burglars get in?", ["back window", "garage", "cellar", "skylight"])},
    locked=("needs question", "Was the place they got in through locked? Answer yes or no first.", ["no", "yes", "yes", "no"]),
    alarm=("needs question", "Was my alarm on? Answer yes or no first.", ["no", "yes", "no", "yes"]),
    money=("needs question", "Did I choose new laptops or vouchers?", ["voucher", "new|replace", "voucher", "new|replace"]),
    laptops=("corrected", "How many laptops have gone?", ["one|1", "two|2", "two|2", "three|3"]),
    lock=("agent, number", "What time will the locksmith be here by?", ["seven|7", "nine|9", "eight|8", "six|6"]),
    plain=("agent, plain", "Am I allowed to tidy up yet? Answer yes or no first.", ["yes"] * 4)))

TRAVEL = dict(name="travel", steps=[
    (None, "Are you back in the UK now?", "Yes, got in last night."),
    ("policy", "What's your policy number?", ["TR 62 5510.", "TR 48 1927.", "TR 75 8036.", "TR 13 6482."]),
    ("where", "Where were you travelling to?", ["Lisbon.", "Krakow.", "Athens.", "Bergen."]),
    ("why", "Was it for work or a holiday?", ["Work.", "Holiday.", "Holiday.", "Work."]),
    ("people", "How many of you are on the claim?", ["Two.", "Four.", "Three.", "Five."]),
    (None, "What went wrong first?", "The flight out was cancelled at the gate."),
    ("told", "Did the airline give you a reason?", ["No.", "Yes.", "No.", "Yes."]),
    ("wait", "How long did you wait for the next one?", ["Nineteen hours.", "Eleven hours.", "Fourteen hours.", "Sixteen hours."]),
    (None, "Did they put you up somewhere?", "No, we slept on the floor."),
    (None, "And then the bag went missing?", "Yes, on the way back."),
    ("bag", "What did the bag look like?", ["Green, with a yellow strap.", "Purple, with a broken wheel.", "Orange, with a football sticker.", "Brown leather, with my initials on it."]),
    (None, "Was there any medicine in it?", "My inhaler, but I've got a spare."),
    ("cost", "What did you spend on things to replace what was in it?", ["About 130 pounds.", "About 210 pounds.", "About 95 pounds.", "About 175 pounds."]),
    (None, "Did you keep the receipts?", "Most of them."),
    ("pay", "We can pay into your bank or post a cheque. Which do you prefer?", ["The second, if that's all right.", "The first, if that's all right.", "The second, if that's all right.", "The first, if that's all right."]),
    ("ref", ["SAY The reference for this claim is 77 304.", "SAY The reference for this claim is 58 261.", "SAY The reference for this claim is 90 417.", "SAY The reference for this claim is 36 895."], "I've written that down."),
    (None, "Did you have any other insurance?", "No, just this."),
    ("people!", "Is there anything to change before I send this off?", ["Yes, my cousin's claiming too, so there are three of us now.", "Yes, my uncle has his own cover, so there are three of us now.",
                "Yes, my nephew's claiming too, so there are four of us now.", "Yes, my friend has her own cover, so there are four of us now."]),
    ("plain", "SAY The airline has to answer you before we can finish this.", "Okay, I'll chase them."),
    (None, "Is email all right for the forms?", "Yes, fine."),
    (None, "Anyone else who can speak on your behalf?", "No, only me."),
], ask=dict(
    bag=("alone", "What did my missing bag look like?", ["yellow strap", "purple", "orange", "initials"]),
    where=("needs question", "Where was I travelling to?", ["Lisbon", "Krakow", "Athens", "Bergen"]),
    told=("needs question", "Did the airline give me a reason? Answer yes or no first.", ["no", "yes", "no", "yes"]),
    wait=("needs question", "How long did I wait for the next flight?", ["nineteen|19", "eleven|11", "fourteen|14", "sixteen|16"]),
    pay=("needs question", "How did I say I want to be paid?", ["cheque", "bank", "cheque", "bank"]),
    people=("corrected", "How many of us are on the claim?", ["three|3", "three|3", "four|4", "four|4"]),
    ref=("agent, number", "What is the reference for this claim?", ["77304", "58261", "90417", "36895"]),
    plain=("agent, plain", "Who has to answer me before you can finish this?", ["airline"] * 4)))

PET = dict(name="pet", steps=[
    (None, "How is she doing now?", "Better, thank goodness."),
    ("policy", "Do you have the policy number?", ["PT 29 7063.", "PT 81 4490.", "PT 45 2918.", "PT 67 5374."]),
    ("name", "What's she called?", ["Biscuit.", "Olive.", "Pepper.", "Clover."]),
    ("age", "How old is she?", ["Six.", "Nine.", "Three.", "Eleven."]),
    (None, "Is she a dog or a cat?", "A dog."),
    ("ate", "What did she eat?", ["A whole bag of raisins.", "Half a box of chocolates.", "Some of my heart tablets.", "A corn on the cob."]),
    ("day", "Which day was that?", ["Friday.", "Tuesday.", "Sunday.", "Wednesday."]),
    ("before", "Has she done anything like it before?", ["Yes.", "No.", "No.", "Yes."]),
    (None, "Which vet did you see?", "The one on the high street, then the emergency one."),
    ("nights", "How many nights did they keep her in?", ["Three.", "Two.", "Four.", "Five."]),
    ("surgery", "Did she have an operation?", ["No.", "No.", "Yes.", "Yes."]),
    ("bill", "What did the bill come to?", ["1840 pounds.", "2210 pounds.", "960 pounds.", "3075 pounds."]),
    (None, "Have you paid it?", "Only the deposit."),
    ("payee", "We can pay the vet directly or pay you. Which works better?", ["The first.", "The second.", "The second.", "The first."]),
    (None, "Is she on any medicine now?", "Two lots, morning and night."),
    ("ref", ["SAY I've opened the claim under number 60 218.", "SAY I've opened the claim under number 74 935.", "SAY I've opened the claim under number 21 684.", "SAY I've opened the claim under number 83 507."], "Thank you."),
    (None, "Is she chipped?", "Yes."),
    ("bill!", "Is any of that wrong?", ["The bill is, sorry, they've just emailed and it's 1920.", "The bill is, sorry, they've just emailed and it's 2050.", "The bill is, sorry, they've just emailed and it's 1015.", "The bill is, sorry, they've just emailed and it's 2990."]),
    ("plain", "SAY We can't cover her special food, I'm afraid.", "I thought that might be the case."),
    (None, "Does she have another check up booked?", "Yes, in a fortnight."),
    (None, "Can the vet talk to us about her?", "Yes, that's fine."),
], ask=dict(
    ate=("alone", "What did my dog eat?", ["raisin", "chocolate", "tablet", "corn"]),
    name=("needs question", "What is my dog called?", ["Biscuit", "Olive", "Pepper", "Clover"]),
    age=("needs question", "How old is my dog?", ["six|6", "nine|9", "three|3", "eleven|11"]),
    surgery=("needs question", "Did my dog have an operation? Answer yes or no first.", ["no", "no", "yes", "yes"]),
    payee=("needs question", "Did I ask you to pay the vet directly? Answer yes or no first.", ["yes", "no", "no", "yes"]),
    bill=("corrected", "What did the vet's bill come to?", ["1920", "2050", "1015", "2990"]),
    ref=("agent, number", "What number is my claim under?", ["60218", "74935", "21684", "83507"]),
    plain=("agent, plain", "Will you cover my dog's special food? Answer yes or no first.", ["no"] * 4)))

CLAIMS = [MOTOR, WATER, THEFT, TRAVEL, PET]
STYLES = ["brief", "chatty", "front", "rambling"]
N_CALLS = len(CLAIMS) * len(STYLES)


def build(k, talk=2):
    """Call k: dict(name, style, messages without the system prompt, facts). talk multiplies how much the agent says around each
    question, and 2 is about what a real agent says (40 to 80 words a turn). A fact has the kind, the question to ask at the end, the
    accepted `keys`, and `needs`: (message number, exact words) pairs that must reach the model for it to be answerable."""
    claim, v = CLAIMS[k // len(STYLES)], k % len(STYLES)
    style, rng = STYLES[v], random.Random(900 + k)
    pick = lambda x: x[v] if isinstance(x, list) else x
    words = lambda pool, n: " ".join(rng.sample(pool, n))
    out, said = [], {}
    for sid, q, a in claim["steps"]:
        q, a = pick(q), pick(a)
        say = q.startswith("SAY ")
        q = q.removeprefix("SAY ")
        agent, caller = q, a
        if style == "chatty":
            agent = f"{words(AGENT_TALK, talk * rng.choice([2, 3, 4, 5]))} {q}"
        elif style == "front":
            agent = f"{q} {words(AGENT_TALK, talk * rng.choice([2, 3, 4, 5]))}"
        elif style == "rambling":
            agent = f"{words(AGENT_TALK, talk * rng.choice([1, 2]))} {q}"
            before, after = words(CALLER_TALK, rng.choice([0, 1, 2])), words(CALLER_TALK, rng.choice([1, 2, 3]))
            caller = " ".join(x for x in (before, a, after) if x)
        out += [{"role": "assistant", "content": agent}, {"role": "user", "content": caller}]
        if sid:
            said.setdefault(sid.rstrip("!"), []).append((len(out) - 2, q, len(out) - 1, a, say))
    facts = []
    for fid, (kind, ask, keys) in claim["ask"].items():
        qi, q, ai, a, say = said[fid][-1]
        needs = [(qi, q)] if say else [(ai, a), (qi, q)] if kind == "needs question" else [(ai, a)]
        if kind == "corrected" and len(said[fid]) == 2:
            needs.append(said[fid][0][:2])                  # "it was Monday" only helps if we know what "it" is
        facts.append(dict(id=fid, kind=kind, ask=ask, keys=keys[v].split("|"), needs=needs))
    return dict(name=claim["name"], style=style, messages=out, facts=facts)
