"""Hand-curated real-NCERT eval set -> data/ncert_eval.jsonl.

Ganita Prakash questions are mostly exploratory, so automatic extraction yields almost nothing
scorable (see ncert_ingest.py). These are the self-contained computational exercises found in the
downloaded chapter PDFs. Question text is the book's, cleaned only where PDF extraction broke it
(fraction bars, superscripts, the rupee glyph). The answer is NOT typed by hand: it is computed by
the verifier from the stated (qtype, params), which spell out how each question was modelled.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ganitguru.verifier import solve  # noqa: E402

ITEMS = [
    # (source pdf, page, class, question, qtype, params)
    ("fegp106.pdf", 4, 6, "What would be the cost of fencing a rectangular park whose length is 150 m and breadth is "
     "120 m, if the fence costs ₹40 per metre?", "fencing_cost", {"l": 150, "b": 120, "rate": 40}),
    ("fegp106.pdf", 10, 6, "The area of a rectangular garden 25 m long is 300 sq m. What is the width of the garden?",
     "rect_missing_side", {"area": 300, "l": 25, "unit": "m"}),
    ("fegp106.pdf", 10, 6, "What is the cost of tiling a rectangular plot of land 500 m long and 200 m wide at the rate "
     "of ₹8 per hundred sq m?", "arith", {"expr": "500*200/100*8", "unit": "₹"}),
    ("fegp106.pdf", 23, 6, "A rectangle having side lengths 5 cm and 3 cm is made using a piece of wire. If the wire is "
     "straightened and then bent to form a square, what will be the length of a side of the square?",
     "arith", {"expr": "2*(5+3)/4", "unit": "cm"}),
    ("fegp106.pdf", 23, 6, "Find the length of the third side of a triangle having a perimeter of 55 cm and having two "
     "sides of length 20 cm and 14 cm.", "arith", {"expr": "55-20-14", "unit": "cm"}),
    ("fegp107.pdf", 29, 6, "Rahim mixes 2/3 litres of yellow paint with 3/4 litres of blue paint to make green paint. "
     "What is the volume of green paint he has made?", "fraction_op", {"expr": "2/3+3/4"}),
    ("gegp101.pdf", 3, 7, "According to the 2011 Census, the population of the town of Chintamani was about 75,000. "
     "How much less than one lakh is 75,000?", "arith", {"expr": "100000-75000"}),
    ("gegp101.pdf", 3, 7, "The estimated population of Chintamani in the year 2024 is 1,06,000. How much more than one "
     "lakh is 1,06,000?", "arith", {"expr": "106000-100000"}),
    ("gegp103.pdf", 34, 7, "How many millimetres make 1 kilometre?", "arith", {"expr": "1000*1000"}),
    ("gegp203.pdf", 18, 7, "What is the largest number that perfectly divides both 306 and 36?", "hcf", {"nums": [306, 36]}),
    ("gegp203.pdf", 7, 7, "Find the HCF of 81 and 243.", "hcf", {"nums": [81, 243]}),
    ("gegp207.pdf", 18, 7, "The weight of a brick is 1 kg more than half its weight. What is the weight of the brick?",
     "solve_linear", {"equation": "w = 1 + w/2", "var": "w"}),
    ("gegp207.pdf", 18, 7, "One quarter of a number increased by 9 gives the same number. What is the number?",
     "solve_linear", {"equation": "n/4 + 9 = n", "var": "n"}),
    ("gegp207.pdf", 25, 7, "A number increased by 36 is equal to ten times itself. What is the number?",
     "solve_linear", {"equation": "n + 36 = 10n", "var": "n"}),
    ("hegp101.pdf", 10, 8, "Given 125² = 15625, what is the value of 126²?", "power", {"base": 126, "exp": 2}),
    ("hegp107.pdf", 19, 8, "Harmain is a 1-year-old girl. Her elder brother is 5 years old. What will be Harmain's age "
     "when the ratio of her age to her brother's age is 1 : 2?", "solve_linear", {"equation": "2a = a + 4", "var": "a"}),
    ("hegp107.pdf", 19, 8, "The mass of equal volumes of gold and water are in the ratio 37 : 2. If 1 litre of water is "
     "1 kg in mass, what is the mass of 1 litre of gold?", "arith", {"expr": "37/2", "unit": "kg"}),
    ("hegp203.pdf", 6, 8, "I have 100 coins in the ratio number of ₹10 coins : ₹5 coins : ₹2 coins : ₹1 coins = "
     "4 : 3 : 2 : 1. How much money do I have in coins?", "arith",
     {"expr": "40*10+30*5+20*2+10*1", "unit": "₹"}),
    ("hegp203.pdf", 14, 8, "If 24 pencils cost ₹120, how much will 20 such pencils cost?", "unitary",
     {"q1": 24, "c1": 120, "q2": 20, "unit": "₹"}),
    ("hegp203.pdf", 14, 8, "It takes 6 hours to fill 2 tanks of the same size with a pump. How long will it take to fill "
     "5 such tanks with the same pump?", "unitary", {"q1": 2, "c1": 6, "q2": 5, "unit": "hours"}),
    ("hegp203.pdf", 14, 8, "A factory requires 42 machines to produce a given number of toys in 63 days. How many "
     "machines are required to produce the same number of toys in 54 days?", "inverse_unitary",
     {"w1": 63, "d1": 42, "w2": 54}),
    ("gegp108.pdf", 24, 7, "Maria bought 8 m of lace to decorate the bags she made for school. She used 1/4 m for "
     "each bag and finished the lace. How many bags did she decorate?", "arith", {"expr": "8/(1/4)"}),
    ("gegp108.pdf", 24, 7, "1/2 metre of ribbon is used to make 8 badges. What is the length of the ribbon used for "
     "each badge?", "fraction_op", {"expr": "(1/2)/8"}),
    ("gegp108.pdf", 24, 7, "A baker needs 1/6 kg of flour to make one loaf of bread. He has 5 kg of flour. How many "
     "loaves of bread can he make?", "arith", {"expr": "5/(1/6)"}),
    ("gegp108.pdf", 25, 7, "If 1/4 kg of flour is used to make 12 rotis, how much flour is used to make 6 rotis?",
     "fraction_op", {"expr": "(1/4)*6/12"}),
    ("gegp108.pdf", 25, 7, "A car runs 16 km using 1 litre of petrol. How far will it go using 2 3/4 litres of petrol?",
     "arith", {"expr": "16*11/4", "unit": "km"}),
    ("gegp204.pdf", 7, 7, "Thejus needs 1.65 m of cloth for a shirt. How many metres of cloth are needed for 3 shirts?",
     "arith", {"expr": "1.65*3", "unit": "m"}),
    ("gegp204.pdf", 7, 7, "Meenu bought 4 notebooks and 3 erasers. The cost of each book was ₹15.50 and each eraser was "
     "₹2.75. How much did she spend in all?", "arith", {"expr": "4*15.50+3*2.75", "unit": "₹"}),
    ("gegp204.pdf", 21, 7, "A 4 m long wooden block has to be cut into 5 pieces of equal length. What is the length of "
     "each piece?", "arith", {"expr": "4/5.0", "unit": "m"}),
    ("gegp204.pdf", 21, 7, "If the perimeter of a regular polygon with 12 sides is 208.8 cm, what is the length of its "
     "side?", "arith", {"expr": "208.8/12", "unit": "cm"}),
    ("hegp201.pdf", 3, 8, "Nandini has 25 marbles, of which 15 are white. What percentage of her marbles are white?",
     "arith", {"expr": "15/25*100", "unit": "%"}),
    ("hegp201.pdf", 4, 8, "In a school, 15 of the 80 students come to school by walking. What percentage of the "
     "students come by walking?", "arith", {"expr": "15/80*100", "unit": "%"}),
    ("hegp201.pdf", 13, 8, "Surya made 60 ml of deep orange paint. How much red paint did he use if red paint made up "
     "3/4 of the deep orange paint?", "arith", {"expr": "60*3/4", "unit": "ml"}),
    ("hegp201.pdf", 19, 8, "I am a carpenter and I make chairs. The cost of materials for a chair is ₹475 and I want to "
     "have a profit margin of 50%. At what price should I sell a chair?", "arith", {"expr": "475*1.5", "unit": "₹"}),
    ("hegp201.pdf", 19, 8, "A clothing shop offers a 25% discount on all shirts. If the original price of a shirt is "
     "₹300, how much will Anwar have to pay to buy this shirt?", "discount_price", {"mp": 300, "pct": 25}),
    ("hegp201.pdf", 20, 8, "A number increased by 20% becomes 90. What is the number?", "solve_linear",
     {"equation": "n + 20/100*n = 90", "var": "n"}),
    ("hegp201.pdf", 24, 8, "The population of a city is rising by about 3% every year. If the current population is "
     "1.5 crore, what is the expected population after 3 years?", "arith", {"expr": "15000000*1.03**3"}),
    ("hegp201.pdf", 28, 8, "The population of Bengaluru in 2025 is about 250% of its population in 2000. If the "
     "population in 2000 was 50 lakhs, what is the population in 2025?", "arith", {"expr": "250/100*5000000"}),
    ("hegp201.pdf", 29, 8, "The bus fares were increased by 3% last year and by 4% this year. What is the overall "
     "percentage price increase in the last 2 years?", "arith", {"expr": "(1.03*1.04-1)*100", "unit": "%"}),
    ("hegp201.pdf", 30, 8, "In a room of 100 people, 99% are left-handed. How many left-handed people have to leave the "
     "room to bring that percentage down to 98%?", "solve_linear",
     {"equation": "100(99 - x) = 98(100 - x)", "var": "x"}),
    ("hegp206.pdf", 12, 8, "A mother is 5 times her daughter's age. In 6 years' time, the mother will be 3 times her "
     "daughter's age. How old is the daughter now?", "solve_linear", {"equation": "5d + 6 = 3(d + 6)", "var": "d"}),
]


def main():
    out = Path("data/ncert_eval.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for src, page, cls, q, qtype, params in ITEMS:
            a = solve(qtype, params)
            fh.write(json.dumps({"source": src, "page": page, "class": cls, "question": q, "qtype": qtype,
                                 "params": params, "verifier_answer": a.text, "answer_kind": a.kind,
                                 "curated": True}, ensure_ascii=False) + "\n")
            print(f"{src:12s} C{cls}  {a.text:>12s}  {q[:70]}")
    print(f"wrote {len(ITEMS)} rows to {out}")


if __name__ == "__main__":
    main()
