# Hand-written test questions (to collect)

This folder is empty on purpose. The template and free-form test sets in
`data/kirana/` were written by code and by Claude, not by native speakers,
so they can't show how the model does on real Hinglish. A set written by
people is the most useful thing to add.

## How to collect it

1. Send `questions_template.csv` to a few friends who text in Hinglish, with
   this description of the shop:

   > A kirana shop keeps a record of its customers (name, city, area, when
   > they joined), its products (name, category, unit, price, stock, which
   > supplier), every bill (date, customer, cash/UPI/card/udhaar, amount,
   > the items on it) and the udhaar book (credit given and repaid). Today is
   > 30 November 2026. Write 15 to 20 questions the shop owner might ask, the
   > way you would type them on WhatsApp. Any spelling is fine.

2. Ask them not to put their name in the file; use a short code such as `w1`.
3. Write the SQL for each question yourself against `data/kirana.sqlite`,
   and save the pairs as `kirana.jsonl`, one per line:

   ```json
   {"id": "hw-001", "db_id": "kirana", "writer": "w1", "question": "...", "sql": "..."}
   ```

4. Check the pairs, then score models on them like any other file:

   ```bash
   python scripts/check_pairs.py data/handwritten/kirana.jsonl
   python eval/run_eval.py --predictor retrieval --data data/kirana/test.jsonl data/handwritten/kirana.jsonl
   ```

Questions that can't be answered from this database are worth keeping in a
separate file: they show what people ask that the schema doesn't cover.
