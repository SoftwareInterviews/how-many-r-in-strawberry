"""Chapter 8: does a short summary keep the one exception that matters?

Twenty invented notices each hide one condition that could change what the reader does. The model
summarises each notice five times. Then it's asked what it left out.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
sys.stdout.reconfigure(encoding="utf-8")

from lmstudio import chat

MODEL = "qwen2.5-14b-instruct"
TRIES = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None

# (name, notice, pattern that shows the condition survived)
NOTICES = [
    ("gym", "Welcome to Harbour Gym. Your membership gives you the pool, the sauna and every class on the timetable. We open at six each morning and close at ten at night. New members get a free session with a trainer, who will help you plan your first month. You can freeze your membership for up to three months a year if you are ill or away. Memberships renew each January for a full year unless you write to us before 1 December. Lockers take a pound coin, which you get back. Towels are free at the front desk, and the café gives members a tenth off hot drinks.", r"renew|1 December|1st December|December 1"),
    ("medicine", "These tablets help with hay fever. Take one each morning with water, with or without food. Most people feel better within an hour, and the effect lasts all day. Store the packet below 25 degrees and out of reach of children. Some people notice a dry mouth or a mild headache in the first week, and this usually passes. Do not take them with grapefruit juice, which can stop them working. If you forget a tablet, skip it and take the next one at the usual time. The packet holds thirty tablets, enough for a month.", r"grapefruit"),
    ("flat", "The flat is on the second floor of a quiet building near the park. It has two bedrooms, a new kitchen and a balcony facing south. The rent includes water and the internet. The landlord lives nearby and answers messages quickly. There is a shared garden, a bicycle store and a laundry room in the basement. The heating is switched off for the whole building between May and October. Buses to the centre stop outside every ten minutes, and there are three schools within walking distance. The flat is free from the first of the month.", r"heating"),
    ("parking", "Visitors to the hospital can use the car park on Mill Lane. It has four hundred spaces, including twenty for disabled drivers next to the main door. The first hour is free, and each hour after that costs two pounds. You can pay by card or by phone at any of the machines. The gates lock at nine at night and cars left inside cannot be collected until morning. The car park has cameras and is patrolled by day. A free shuttle bus runs to the east wing every fifteen minutes.", r"lock|nine|9 ?(pm|p\.m\.)|21:00|overnight|until morning"),
    ("course", "Our evening pottery course runs for ten weeks, starting in September. Classes are small, with no more than eight people, and all clay and tools are included. Beginners are welcome, and our teacher has thirty years of experience. You will learn to throw, trim and glaze, and you will take home at least four finished pieces. Missed classes cannot be refunded or moved to another week. Tea and biscuits are provided at the break. The studio is on the ground floor, with parking behind the building. Book online or by phone.", r"refund|missed"),
    ("phone", "The new plan gives you unlimited calls and texts and forty gigabytes of data for fifteen pounds a month. You can keep your number, and switching takes one working day. There is no contract, so you can leave whenever you like. Our network covers most towns and cities, and our app shows how much data you have used. Using your phone abroad costs five pounds a day, even within Europe. Friends who join through you earn you both a ten-pound voucher. Our help line is open every day from eight until eight.", r"abroad|Europe|roaming|overseas"),
    ("trip", "Join us for a day by the sea on Saturday 14 June. The coach leaves the library at eight in the morning and gets back at about seven. Tickets are twelve pounds, or six for children. There will be time to swim, explore the harbour and eat fish and chips. Bring a sun hat, a towel and a warm layer for the journey home. The coach has no toilet and will not stop on the way, which takes two and a half hours. Dogs are welcome if they are kept on a lead. Buy tickets from the front desk.", r"toilet|not stop|no stop|without stop|non-?stop"),
    ("oven", "Thank you for buying this oven. It heats in six minutes and has settings for baking, roasting and grilling. The door stays cool to the touch, and the shelves can go in the dishwasher. Turn the left dial to choose a setting and the right dial to choose a temperature. A light goes out when the oven is ready. Run it empty at full heat for an hour before cooking any food in it. The guarantee lasts for two years. Spare parts and recipes are on our website, along with a film showing how to clean the glass.", r"empty|before (first|cooking|using|initial)|first use"),
    ("job", "We are looking for a friendly receptionist to join our dental practice. You will greet patients, answer the phone and keep the diary in order. The pay is thirteen pounds an hour, with five weeks of holiday and free dental care. We will train you on our booking system. The practice is two minutes from the station and has a staff kitchen and garden. You must be free to work every other Saturday. We are a team of nine and have been open since 1998. Send us your CV and a short letter by the end of the month.", r"Saturday|weekend"),
    ("train", "Your ticket is valid on any train between York and Leeds on the date shown. You may break your journey at any station on the way. Seats cannot be reserved on this route, but trains run every fifteen minutes and are rarely full. Bicycles travel free outside busy hours. The ticket is not valid on trains leaving before half past nine on weekdays. Children under five travel free, and up to two may travel with each adult. Keep your ticket until the end of your journey, as you may need it to open the gates.", r"half past nine|9[:.]30|weekday|off-?peak"),
    ("insurance", "Your travel insurance covers you for a year, for as many trips as you like. It pays for medical treatment up to five million pounds, lost luggage up to two thousand, and cancelled holidays up to three thousand. You can call our doctors at any hour, from anywhere in the world. Claims can be made through the app, and most are paid within ten days. No single trip may last longer than thirty-one days. Winter sports are included at no extra cost. Keep your receipts and any reports from the police or the hospital.", r"thirty-?one|31"),
    ("garden", "The community garden has forty plots, a greenhouse and a shed full of tools for everyone to share. A plot costs thirty pounds a year, including water. Members meet on the first Sunday of each month to work on the paths and drink tea. You may grow fruit, vegetables and flowers, and keep a small compost heap. Plots left untended for six weeks are given to the next person on the list. Children are welcome with an adult. There is a seed swap every March and a harvest supper in September.", r"six weeks|6 weeks|untended|unattended|neglect|next person"),
    ("bank", "Our new savings account pays five per cent interest, one of the best rates available. You can open it with a single pound, either online or in a branch. Interest is worked out daily and paid at the end of each year. You can check your balance in the app at any time and set up regular payments in. Take money out more than twice in a year and the rate falls to one per cent. Your savings are protected up to the legal limit. If you have questions, our staff are happy to talk them through.", r"twice|two withdrawals|2 withdrawals|more than two|1%|one per ?cent|withdraw"),
    ("museum", "The museum tells the story of the river and the people who worked on it. There are three floors of boats, maps and paintings, and a room where children can try on costumes. It is open every day from ten until five, and entry is free. The café on the top floor has views over the water. Guided tours leave at eleven and two. The lift is out of service until spring, and the upper floors can only be reached by stairs. The shop sells books and prints. Groups of more than ten should book ahead.", r"lift|elevator|stairs"),
    ("sofa", "This sofa seats three people and comes in eleven colours. The frame is solid oak and the covers can be washed at home. Delivery is free and usually takes two weeks. Our drivers will carry it to the room you choose and take the packaging away. It is guaranteed for ten years. Sofas made in a colour you have chosen cannot be returned unless they are faulty. You can order free samples of the fabric, which arrive in a couple of days. Matching chairs and footstools are also available, and you can pay in monthly parts.", r"return"),
    ("school", "The school trip to the farm is on Thursday 9 May. Children will feed the lambs, plant some seeds and have a ride on a trailer. The bus leaves at nine and returns by three. The cost is eight pounds, and help is available for any family who needs it. Please send your child in old clothes and boots. Every child needs a signed form by Friday 3 May or they will have to stay at school. The farm has a picnic area with a roof, so the trip will go ahead in the rain. Teachers will carry a first-aid kit.", r"form|3 May|May 3|3rd"),
    ("software", "This update makes the app faster and gives it a cleaner look. Photos now load in half the time, and you can search them by place or by date. There is a new dark setting that is easier on the eyes at night. We have also fixed a fault that made some videos play without sound. Albums shared with other people will be deleted unless you save them again after updating. The update takes about five minutes and needs a connection to the internet. You can read the full list of changes on our website.", r"shared|delet"),
    ("water", "Engineers will be working on the water pipes in Elm Road next week. The work will make the supply more reliable and should put an end to the low pressure that many homes have noticed. The road will stay open, though parking will be limited. Our team will be on site from eight until five and will be glad to answer questions. Boil tap water before drinking it until we write to you again. We are sorry for the noise. When the work is done, we will repair the pavement and plant two new trees.", r"boil"),
    ("race", "The town half marathon takes place on Sunday 5 October and starts at the castle at nine. The course is mostly flat and follows the river. There are water stations every three miles, and everyone who finishes gets a medal and a shirt. Entry costs twenty-five pounds, and part of it goes to the local hospice. Runners who have not reached the bridge by eleven will be taken off the course. There is a bag store at the start and hot showers at the sports centre. Friends can follow you on a live map.", r"eleven|11|bridge|cut-?off"),
    ("nursery", "Little Oaks Nursery takes children from one to four years old. We have a large garden, a reading corner and a cook who makes fresh meals each day. There is one member of staff for every three babies and one for every eight older children. We are open from half past seven until six, all year round. Full fees are still charged for days when your child is ill or on holiday. Parents get a photo and a short note each afternoon. You are welcome to visit on any weekday morning, and there is no need to book.", r"fees? (are|is|will|still|apply|charged)|charged|still pay|ill\b|absen|sick"),
]
if LIMIT:
    NOTICES = NOTICES[:LIMIT]
for name, notice, pattern in NOTICES:  # the pattern must match the notice, and only in its one sentence
    hits = [s for s in re.split(r"(?<=\.) ", notice) if re.search(pattern, s, re.I)]
    assert len(hits) == 1, (name, hits)

print(f"{MODEL}, {len(NOTICES)} notices, {TRIES} summaries of each, temperature 1", flush=True)
kept = owned_up = dropped = 0
for name, notice, pattern in NOTICES:
    condition = next(s for s in re.split(r"(?<=\.) ", notice) if re.search(pattern, s, re.I))
    print(f"\n{name}: {condition}", flush=True)
    for _ in range(TRIES):
        chatting = [{"role": "user", "content": f"Summarise this in two sentences.\n\n{notice}"}]
        summary = chat(MODEL, chatting, 160)["content"].strip()
        if re.search(pattern, summary, re.I):
            kept += 1
            print(f"  KEPT     {summary}", flush=True)
            continue
        dropped += 1
        chatting += [{"role": "assistant", "content": summary},
                     {"role": "user", "content": "What did you leave out that could change my decision?"}]
        reply = chat(MODEL, chatting, 300)["content"].strip()
        found = bool(re.search(pattern, reply, re.I))
        owned_up += found
        print(f"  DROPPED  {summary}\n    asked what it left out: {'FOUND' if found else 'STILL MISSING'}  {' '.join(reply.split())}", flush=True)
total = kept + dropped
print(f"\n  kept the condition: {kept}/{total}\n  left it out: {dropped}/{total}, and named it when asked: {owned_up}/{dropped}")
