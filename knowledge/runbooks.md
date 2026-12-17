# NetPulse network operations runbooks

Source: NetPulse internal runbooks (written for this project, based on standard telecom network operations practice). These are the steps the operations team follows.

## Fiber cut
Signs: several towers in the same area lose backhaul at the same time; availability drops to 0 and complaints say "no signal" or "no internet" together. Steps: 1. Confirm the affected towers from network events. 2. Check for civil work or road digging reported in the area. 3. Raise a P1 ticket to the field fiber team with the tower list. 4. Switch traffic to a backup microwave link if available. 5. Send customers in the area one proactive message with an estimated restore time. Typical restore time: 4 to 8 hours.

## Power failure at a tower site
Signs: one tower goes down, often at night or during storms; neighbouring towers stay up but get congested. Steps: 1. Check the site's battery and generator alarm. 2. Raise a P2 ticket to the site energy team. 3. If the battery backup will end within 2 hours, escalate to P1. 4. Inform customers only if the outage lasts more than 1 hour. Typical restore time: 1 to 3 hours.

## Congestion
Signs: towers are up but latency and packet loss rise at peak hours (7 pm to 11 pm), in crowded areas such as malls, tech parks and stations. Complaints say "slow internet" or "videos buffering", not "no signal". Steps: 1. Confirm high load and latency above benchmark on the towers. 2. Rebalance traffic to neighbouring cells. 3. Raise a capacity-planning ticket if congestion repeats on 3 or more days in a week. No compensation applies because service is available.

## Recharge or payment failure
Signs: complaints about money debited but plan not active; network events are normal. Steps: 1. This is a billing issue, not a network issue. Route it to the billing team. 2. Failed recharges are normally reversed automatically; tell the customer to share the transaction ID. Never promise an amount or a date that billing has not confirmed.

## Spam and fraud calls
Signs: complaints about unknown callers, fake KYC messages or prize calls. Steps: route to the fraud desk, advise the customer to report the number through the operator app or the government's Sanchar Saathi Chakshu facility, and never ask the customer for an OTP or PIN.
