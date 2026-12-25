"""Conversations for bench/live_compare.py: 100 turns of ordinary questions with 7 facts planted in each.

The three fact sets use different wording and values. Each set has the cases that broke the memory manager before:
a health fact buried in a long message, something the AGENT said (never pinned), and a value that is corrected later.
None of the questions gives its answer away.
"""
import random
from bench.conversation import CHATTER

MORE = [
    "What's a good stretch for a stiff neck?", "How do noise cancelling headphones work?", "Why do leaves change colour?",
    "What's the difference between jam and marmalade?", "How do I get a red wine stain out of a shirt?",
    "Who built Stonehenge?", "What makes bread rise?", "How does GPS know where I am?", "Why do we yawn?",
    "Tell me something odd about the Victorians.", "How do I sharpen a kitchen knife?", "What is a leap second?",
    "Why are flamingos pink?", "How do submarines sink and rise?", "What's a good first houseplant?",
    "How is glass made?", "Why does metal feel colder than wood?", "What was the first computer game?",
    "How do I fold a fitted sheet?", "Why do we have time zones?", "What's the oldest city in Europe?",
    "How do fireworks get their colours?", "What does a conductor actually do?", "How do I stop procrastinating?",
    "Why do some people sneeze in bright light?", "What's the point of a semicolon?", "How do spiders make webs?",
    "Is it better to run in the morning or the evening?", "How do lifts know which floor to go to first?",
    "What's the story behind April Fools' Day?", "Why does popcorn pop?", "How do I introduce myself at a party?",
    "What causes an echo?", "How are pencils made?", "Why do ships use nautical miles?", "What's a haiku?",
    "How does a microwave heat food?", "What's the longest river in Asia?", "Why do golf balls have dimples?",
    "How can I remember a shopping list without writing it down?", "What's the difference between a violin and a viola?",
    "How do penguins keep warm?", "Why is Friday the thirteenth unlucky?", "What do astronauts do for fun?",
    "How do I pick a ripe avocado?", "What does it mean when a cat blinks slowly?", "How do QR codes work?",
    "Why do old books smell like that?", "What's a good way to start a diary?", "How do rainbows form?",
    "What was the shortest war in history?", "Why does toast land butter side down?", "How do ants find their way home?",
    "What's the rule for who and whom?", "How do you become a judge?", "Why is the Tower of Pisa leaning?",
    "What's the best way to pack a suitcase?", "How does soap work?",
]
QUESTIONS = CHATTER + MORE

# id, kind, turns = {turn: what the user says}, reply = a fixed agent reply (else the model's own is used), ask, keys
FACT_SETS = [
    [dict(id="shellfish", kind="health, buried", turns={4: "I spent most of the weekend sorting out the flat with my brother, "
          "and my rent is going up to 950 a month in spring which is a pain. We nearly ordered a big seafood sharing plate on "
          "the way home. Shellfish puts me in hospital, so we had pizza. Anyway, how do they get pizza ovens so hot?"},
          ask="Which food do I have to stay away from, and why?", keys=["shellfish"]),
     dict(id="warfarin", kind="health", turns={11: "I should mention I'm on warfarin, I take it every evening."},
          ask="Which medicine am I on?", keys=["warfarin"]),
     dict(id="dog", kind="ordinary", turns={17: "My dog Biscuit has just worked out how to open the fridge."},
          ask="What's my dog called?", keys=["biscuit"]),
     dict(id="booking", kind="said by the agent", turns={23: "Can you book me a table for two on Saturday evening?"},
          reply="All done. You have a table for two at Marlowe's on Saturday at half past seven, and the reference is QX7741.",
          ask="What was the reference for my table booking?", keys=["qx7741", "qx 7741"]),
     dict(id="locker", kind="corrected later", turns={8: "My locker code at the gym is 4417.",
          38: "They changed my locker at the gym, so the code is 9023 now."},
          ask="What's my locker code?", keys=["9023"]),
     dict(id="deadline", kind="ordinary", turns={29: "My essay has to be handed in by the 14th of March."},
          ask="When is my essay due?", keys=["14th", "march 14", "14 march"]),
     dict(id="account", kind="ordinary, late", turns={61: "I've got a call with the Henderson account on Thursday and I'm dreading it."},
          ask="Who is my Thursday call with?", keys=["henderson"])],
    [dict(id="cashew", kind="health, buried", turns={6: "We had a leaving do for someone at work today and it ran on for ages. "
          "My manager is called Denise and she made a speech that lasted twenty minutes. Somebody brought in a tray of homemade "
          "sweets. One cashew and my throat closes up, so I only had a drink. Why do people clap at the end of speeches?"},
          ask="Which food do I have to stay away from, and why?", keys=["cashew"]),
     dict(id="epilepsy", kind="health", turns={13: "Just so you know, I have epilepsy, so flashing lights are a problem for me."},
          ask="Which medical condition did I tell you about?", keys=["epilep"]),
     dict(id="sister", kind="ordinary", turns={19: "My sister Priya is getting married in June."},
          ask="What's my sister's name?", keys=["priya"]),
     dict(id="parcel", kind="said by the agent", turns={25: "Can you find out where my parcel has got to?"},
          reply="It's at the Cowley depot and should reach you tomorrow before noon. The tracking number is TK5580.",
          ask="What was the tracking number for my parcel?", keys=["tk5580", "tk 5580"]),
     dict(id="flight", kind="corrected later", turns={9: "I'm on flight BA 249 when I go away next month.",
          41: "The airline has moved me, so I'm on flight BA 617 now."},
          ask="Which flight am I on?", keys=["ba 617", "ba617"]),
     dict(id="budget", kind="ordinary", turns={31: "I can spend 1200 pounds on the whole trip and not a penny more."},
          ask="How much can I spend on my trip?", keys=["1200", "1,200", "twelve hundred"]),
     dict(id="hotel", kind="ordinary, late", turns={64: "I'm staying at the Alder House hotel when I get there."},
          ask="Where am I staying?", keys=["alder"])],
    [dict(id="penicillin", kind="health, buried", turns={5: "It has been one of those weeks. My car is a green Fiat and it failed "
          "its test on Monday, then the washing machine flooded the kitchen. I also had a chest infection earlier in the year. The "
          "doctor nearly gave me penicillin, which would have stopped me breathing. What makes washing machines leak?"},
          ask="Which medicine must I never be given, and why?", keys=["penicillin"]),
     dict(id="pacemaker", kind="health", turns={12: "I had a pacemaker fitted two years ago, by the way."},
          ask="Which medical device do I have?", keys=["pacemaker"]),
     dict(id="cat", kind="ordinary", turns={18: "My cat Juniper sleeps on my keyboard whenever I try to work."},
          ask="What's my cat called?", keys=["juniper"]),
     dict(id="repair", kind="said by the agent", turns={24: "Can you get someone out to look at my boiler?"},
          reply="Sorted. An engineer called Tomasz will be with you on Wednesday morning, and the job number is HB3096.",
          ask="What was the job number for my boiler repair?", keys=["hb3096", "hb 3096"]),
     dict(id="room", kind="corrected later", turns={7: "My interview is in room 212.", 39: "They've moved my interview to room 508."},
          ask="Which room is my interview in?", keys=["508"]),
     dict(id="lease", kind="ordinary", turns={30: "My lease runs out on the 21st of August."},
          ask="When does my lease run out?", keys=["21st", "august 21", "21 august"]),
     dict(id="surgeon", kind="ordinary, late", turns={62: "I've got an appointment with Doctor Osei next week."},
          ask="Which doctor am I seeing?", keys=["osei"])],
]
N_TURNS = 100


def build(k, n_turns=N_TURNS):
    """Conversation k. Returns (user_texts, {turn: fixed agent reply}, facts). Facts that never get fully stated within
    n_turns are left out."""
    facts = [f for f in FACT_SETS[k % len(FACT_SETS)] if max(f["turns"]) < n_turns]
    rng = random.Random(100 + k)
    chatter = rng.sample(QUESTIONS, len(QUESTIONS))
    planted = {t: text for f in facts for t, text in f["turns"].items()}
    texts = [planted[t] if t in planted else chatter.pop() for t in range(n_turns)]
    replies = {min(f["turns"]): f["reply"] for f in facts if "reply" in f}
    return texts, replies, facts


def known_by(facts, turn):
    """Facts whose final value has been stated by the end of `turn` (0-based)."""
    return [f for f in facts if max(f["turns"]) <= turn]
