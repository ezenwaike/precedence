# Decisions

One entry per decision, in your own words: what you chose, what else you considered, and why.
Newest at the bottom.

### 2026-12-08 — Retaining Monetary Fractional Accuracy
- **Decision:** Rather than expressing cents as a decimal, I have chosen to express them as a whole number (ex: 1.50 dollars -> 150 cents) in the engine. This is relevant to the arithmetic done in F10.
- **Options considered:** I considered simply rounding the number after adding, but this adds an extra layer of careful arithmetic whereas comparing whole cents is correct by design. Another option was to simply leave it as is, but this would result in the model being rewarded for incorrect answers.
- **Why:** Given that computers store numbers in binary, certain decimals can't be written exactly in binary and will always be very slightly off. For example, a computer calculates 6203.64 + 36491.59 = 42695.229999999996 which would cause a ≥ 42695.23 check to fail.
