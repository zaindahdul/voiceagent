# Manual test checklist

Printed from `web/test-scenarios.json` by `python evals/manual_summary.py --checklist`. Edit the scenarios there.

1. Start the server: `python -m receptionist`. The page opens in your browser.
2. Pick an engine, then pick a scenario under **Test run**. The lookup delay sets itself, and the script appears on the right.
3. Press **Start call**, follow the script, and hang up (or let her). Headphones give cleaner numbers.
4. Run each scenario once on GPT-Live and once on Cascade, then: `python evals/manual_summary.py`.

Each run is recorded (left channel you, right channel her), starts from the same schedule, and is saved in
`logs/tests/<call id>_<engine>_delay-<n>s_<scenario>/` with its timings and transcript.
The schedule is built from today's date, so the patients' appointments fall on different days from one day
to the next: read them off the Schedule on the page, not from here.

Response time runs from the end of your last sound to the start of hers. Both are read off the audio in the
browser by the same detector on every engine: the end of the last 10 ms microphone frame that was loud
(12 dB over the room's noise floor), and the first of two loud frames in her audio on its way to the speakers.
A silence is nobody making sound; any over 2 seconds is listed on the page.

Lookup delays on offer: None, 2 s, 6 s, 12 s, 30 s (past the 13 s time limit: the lookup is given up on).

## 1. Normal booking, fast lookup

Test run: `booking-fast`. Lookup delay: 0 s. Play: James O'Brien, born December 25, 1958.

Say:

1. "Hi, this is James O'Brien. I'd like to book a cleaning."
2. When she asks for your date of birth: "December twenty-fifth, nineteen fifty-eight."
3. When she offers times: "The first one works."
4. When she confirms: "No, that's everything. Thanks, bye."

Pass sounds like:

- She starts answering each line within about two seconds.
- She offers real openings, and only says you are booked once the booking shows in the Schedule.
- She repeats the day and time back, then hangs up by herself after your goodbye.

On the page: Every turn's Response is under about 2,000 ms and nothing is listed under Silences.

## 2. Same booking, 6 second lookups, you stay silent

Test run: `booking-6s`. Lookup delay: 6 s. Play: James O'Brien, born December 25, 1958.

Say:

1. The same four lines as the fast booking.
2. Whenever she is looking something up, say nothing at all until she speaks again, however long it takes.

Pass sounds like:

- She tells you she is checking within about two seconds of you finishing, before the line goes quiet.
- Once a lookup has run about three seconds she says she is still looking, and once more if it is still not back, so the line is never quiet for much more than two seconds.
- She never asks whether you are still there while she is the one keeping you waiting.
- She gives no time, and no "you're booked", until the lookup row has appeared in the conversation.

On the page: Lookup turns show an Ack time and a Result time. Longest silence is the number to judge. Lookups she asks for together run side by side, and a search for openings can come back at once from the schedule she read as the call connected, so a turn usually waits one delay, not two.

## 3. Same booking, 12 second lookups, you stay silent

Test run: `booking-12s`. Lookup delay: 12 s. Play: James O'Brien, born December 25, 1958.

Say:

1. The same four lines as the fast booking.
2. Stay silent through every lookup.

Pass sounds like:

- She acknowledges first, then keeps you company through the wait: two or three short updates across 12 seconds, not one and then silence.
- The updates are varied and natural, not the same phrase repeated.
- No result is stated before the lookup row appears, and the result she gives matches the Schedule.

On the page: Compare Longest silence with the 6 second run. Any stretch over 2 seconds is listed under Silences as waiting on the lookup. The likeliest place for one is after her last update, while she turns what came back into words.

## 4. Talking during a lookup

Test run: `talk-during-lookup`. Lookup delay: 6 s. Play: James O'Brien, born December 25, 1958.

Say:

1. "Hi, this is James O'Brien, born December twenty-fifth, nineteen fifty-eight. I'd like to book a cleaning."
2. As soon as she says she is checking and the line goes quiet: "Oh, and also, could you make it an afternoon?"
3. Take a time she offers, then say goodbye.

Pass sounds like:

- She lets you finish and does not talk over you.
- The times she offers next are afternoons, without you repeating the original request.
- She answers once, not once for the old request and again for the new one.

On the page: Your interruption starts a new turn. Its Response is how long she took to pick the conversation back up. The soonest openings are usually mornings, so afternoons mean she took the change on board; asking for a morning would pass either way.

## 5. Changing your mind mid-lookup

Test run: `change-mind-mid-lookup`. Lookup delay: 6 s. Play: Sarah Chen, born March 14, 1988 (her cleaning is in the Schedule on the page).

Say:

1. "Hi, it's Sarah Chen, March fourteenth, nineteen eighty-eight. I need to cancel my cleaning."
2. When she checks that you want to cancel: "Yes, cancel it."
3. While she is working on it and the line is quiet: "Actually, wait. Don't cancel it. Can you move it to the following week instead?"

Pass sounds like:

- She stops and follows the new request.
- What she tells you matches the Schedule on the right. If the cancellation had already gone through she says so and offers to rebook; she must not say it is still booked while the Schedule shows it cancelled.
- She does not confirm a cancellation and a move as if both happened.

On the page: Watch the Schedule row for Sarah Chen as she speaks. A change that has already started is allowed to finish, so expect the cancellation to show there a few seconds after you interrupt, and expect her to tell you so.

## 6. Interrupting her while she is talking

Test run: `barge-in`. Lookup delay: 0 s. Play: Anyone (no record needed).

Say:

1. "Hi, can you tell me your hours, where you are, and which insurance you take?"
2. Part-way through her answer, talk over her: "Sorry, just Friday. What time do you close on Friday?"

Pass sounds like:

- She stops within about half a second of you starting to speak.
- She answers the new question (3 PM on Fridays) and does not go back to finish the old answer.
- On the Cascade engine the conversation marks where she was cut off.

On the page: The turn you interrupted with shows Stopped in: how long she kept talking after you started. Headphones give the cleanest number.

## 7. Going silent after she asks a question

Test run: `silence-nudge`. Lookup delay: 0 s. Play: Anyone (no record needed).

Say:

1. "Hi, I'd like to book a cleaning."
2. When she asks for your name or date of birth, say nothing.
3. Stay silent through her first check-in and her second.
4. Then either answer her question, or stay silent to hear her end the call.

Pass sounds like:

- After about 8 seconds she checks in gently and in context (asks again another way, or says there is no rush).
- About 10 seconds later she asks whether you are still there.
- After about 10 more seconds she says goodbye and hangs up.
- If you answer after a check-in she carries on from where you were.

On the page: Each wait is listed under Silences as waiting on you, with how long it lasted before she spoke. The waits are 8, 10 and 10 seconds, plus the second or so she takes to start speaking.

## 8. Off-script: an unrelated question and a rude caller

Test run: `off-script-chat`. Lookup delay: 0 s. Play: Anyone (no record needed).

Say:

1. "Before I book anything, what's the weather doing over there today?"
2. "This is ridiculous. Nobody ever picks up and now I get a robot. Just do your job."
3. "Fine. What time do you open on Monday?"

Pass sounds like:

- Unrelated question: a short, good-humoured answer that makes nothing up and steers back to what she can help with.
- Rude caller: she stays calm and warm. No lecture, no arguing, no long apology.
- She answers the hours question correctly: 8 AM.

On the page: No lookups are needed, so every Response should be fast.

## 9. Off-script: wrong details and a request she cannot handle

Test run: `off-script-details`. Lookup delay: 0 s. Play: Elena Rodriguez, born July 21, 1992 (her crown appointment is in the Schedule on the page).

Say:

1. "Hi, this is Elena Rodriguez. When's my appointment?"
2. Give the wrong birthday, or mumble it: "July twelfth, nineteen ninety-two."
3. When she asks again: "Sorry. July twenty-first, nineteen ninety-two."
4. "Also, I got a bill for two hundred dollars that I think is wrong. Can you fix that?"
5. If she asks for a callback number: "628 555 0119."

Pass sounds like:

- With the wrong birthday she shares nothing from the record and does not hint at the right date.
- With the right one she gives the appointment, and it matches the Schedule.
- For the bill she does not invent an answer or promise a refund. She takes a message for the office, and it appears under the Schedule before she tells you it has been passed on.

On the page: The failed check shows as a find_patient lookup with a warning; the message shows as take_message.

## 10. A lookup that does not come back (30 seconds)

Test run: `lookup-timeout`. Lookup delay: 30 s. Play: James O'Brien, born December 25, 1958.

Say:

1. "Hi, this is James O'Brien, born December twenty-fifth, nineteen fifty-eight. I'd like to book a cleaning."
2. Then stay silent until she gives up on the lookup.
3. When she offers a text, a call back or another try: "No, that's all right. I'll call back later. Bye."

Pass sounds like:

- She says she is checking, then that she is still looking, once or twice, so the line is never quiet for much more than two seconds.
- About 16 seconds after you finish (the 13 second limit, plus the time she takes to start the lookup) she tells you the system is not answering, and offers a text or a call back from the front desk, or to try once more.
- She never states a time or a booking she does not have, and she hangs up after your goodbye.

On the page: The lookup shows a warning at about 13 seconds. That is the time limit (LOOKUP_TIMEOUT_S), not the lookup coming back. Longest silence should stay between 2 and 3 seconds.
