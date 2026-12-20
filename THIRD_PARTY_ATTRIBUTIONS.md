# Third-Party Model & Dataset Attributions

This document provides upstream model notices, dataset citations, license links, modification statements, and filtered track-level attributions for `hkomi-transcribe-nano-ja`, `hkomi-transcribe-pico-ja`, and their GGUF companion releases.

> Independent community models by hKomi (Apache-2.0). Not affiliated with or endorsed by Cohere.

## 1. Upstream Models (Apache-2.0)

- **Base architecture & initialization:** `CohereLabs/cohere-transcribe-2.0-nano` — Apache-2.0 (https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano, https://www.apache.org/licenses/LICENSE-2.0)

- **Distillation teacher:** `CohereLabs/cohere-transcribe-2.0` — Apache-2.0 (https://huggingface.co/CohereLabs/cohere-transcribe-2.0)

- **Modifications by hKomi (Apache-2.0 §4(b)):** Japanese-specialized knowledge distillation, Conformer encoder compression (`24L@2304 -> 16L@1536`, Pico), timestamp alignment preservation, and GGUF v3 conversion & quantization.

## 2. Speech Training Datasets

- **Emilia-YODAS/JA** (subset of `Amphion/Emilia-Dataset`, Amphion / OpenDataLab; https://huggingface.co/datasets/Amphion/Emilia-Dataset) — **CC-BY-4.0** (https://creativecommons.org/licenses/by/4.0/). Strictly the `Emilia-YODAS/JA` subset only (excluding the `CC-BY-NC` `Emilia` subset).

- **Mozilla Common Voice 22.0 (Japanese)** (Mozilla Foundation, mirrored at https://huggingface.co/datasets/fsicoli/common_voice_22_0) — **CC0-1.0** (https://creativecommons.org/publicdomain/zero/1.0/). Train/dev/other splits only (`test` split held out).

- **ESPnet YODAS3.1 (Japanese)** (`espnet/yodas3.1`, https://huggingface.co/datasets/espnet/yodas3.1) — dataset packaged under **CC-BY-4.0** (https://creativecommons.org/licenses/by/4.0/) from source YouTube Creative Commons recordings originally licensed under **CC-BY-3.0** (https://creativecommons.org/licenses/by/3.0/). Filtered Japanese subset. Requested citation: William Chen, Shinnosuke Takamichi, Sayaka Shiota, Satoru Fukayama, Samuele Cornell, and Shinji Watanabe, *"YODAS v3: Over 1 Million Hours of High-Bandwidth, Stereophonic, Multilingual Speech"*, Interspeech 2026.

- **Google FLEURS (`ja_jp`)** (Google; https://huggingface.co/datasets/google/fleurs) — **CC-BY-4.0** (https://creativecommons.org/licenses/by/4.0/). Train and validation splits only (`test` split held out). Citation: Alexis Conneau et al., *"FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech"*, IEEE SLT 2022.

## 3. Background Noise & Music Augmentation (Filtered MUSAN — OpenSLR 17)

- **Corpus citation & packaging license:** David Snyder, Guoguo Chen, and Daniel Povey, *"MUSAN: A Music, Speech, and Noise Corpus"*, arXiv:1510.08484 (2015), OpenSLR 17 (https://www.openslr.org/17/; corpus packaged under **CC-BY-4.0**, with individual track licenses below).

- **Training whitelist:** Strictly restricted to 3 folders (`1,013` training tracks; `0` overlap with the `100`-clip evaluation split; `music/fma`, `music/fma-western-art`, `music/hd-classical`, and `music/jamendo` excluded from training augmentation).

- **`noise/free-sound` (795 tracks):** Marked in upstream MUSAN `noise/free-sound/LICENSE` as Public Domain recordings from https://www.freesound.org/ (note: the MUSAN paper characterizes public-domain status under US copyright terms).

- **`noise/sound-bible` (85 tracks; 84 matched by ID in upstream `noise/sound-bible/LICENSE`, 1 unmatched: `noise-sound-bible-0000`):** Public Domain and CC-BY-3.0 (https://creativecommons.org/licenses/by/3.0/) recordings from https://soundbible.com/. Note: `noise-sound-bible-0000` is present in OpenSLR 17 `noise/sound-bible/` without a matching track-ID entry in the upstream `noise/sound-bible/LICENSE` file.

- **`music/rfm` (133 tracks; 133 matched by ID in upstream `music/rfm/LICENSE`):** Instrumental royalty-free music by Kevin MacLeod (https://incompetech.com/) under **CC-BY-3.0** (https://creativecommons.org/licenses/by/3.0/).

### 3a. Matched `noise/sound-bible` Track Attributions

- `noise-sound-bible-0001`: Title: Answering Machine Beep | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/5-Answering-Machine-Beep.html
- `noise-sound-bible-0002`: Apple Bite | License: Attribution 3.0 | Recorded by Simon Craggs | http://soundbible.com/1968-Apple-Bite.html
- `noise-sound-bible-0003`: Title: Audience Applause | License: Attribution 3.0 | Recorded by Matthiew11 | http://soundbible.com/2087-Audience-Applause.html
- `noise-sound-bible-0004`: Title: Babbling Brook | License: Public Domain | Recorded by stephan | http://soundbible.com/1776-Babbling-Brook.html
- `noise-sound-bible-0005`: Title: Background Noise | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/531-Background-Noise.html
- `noise-sound-bible-0006`: Title: Banana Slap | License: Public Domain | Recorded by AngryFlash | http://soundbible.com/2047-Banana-Slap.html
- `noise-sound-bible-0007`: Title: Missile Alert | License: Attribution 3.0 | Recorded by BOMB SIREN | http://soundbible.com/2056-Missile-Alert.html
- `noise-sound-bible-0009`: Title: Buzz Fade Out | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1198-Buzz-Fade-Out.html
- `noise-sound-bible-0010`: Title: Buzz | License: Attribution 3.0 | Recorded by KP | http://soundbible.com/1581-Buzz.html
- `noise-sound-bible-0011`: Title: Canadian Geese Migration | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1861-Canadian-Geese-Migration.html
- `noise-sound-bible-0012`: Title: Best Cardinal Bird | License: Attribution 3.0 | Recorded by PsychoBird | http://soundbible.com/1515-Best-Cardinal-Bird.html
- `noise-sound-bible-0013`: Title: Cat Meow 2 | License: Attribution 3.0 | Recorded by Cat Stevens | http://soundbible.com/1954-Cat-Meow-2.html
- `noise-sound-bible-0014`: Title: Cicada | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/920-Cicada.html
- `noise-sound-bible-0015`: Title: City Ambiance | License: Public Domain | Recorded by lezer | http://soundbible.com/1266-City-Ambiance.html
- `noise-sound-bible-0016`: Title: City Centre | License: Attribution 3.0 | Recorded by Hopeinawe | http://soundbible.com/2000-City-Centre.html
- `noise-sound-bible-0017`: Title: Coin Drop | License: Public Domain | Recorded by Willem Hunt | http://soundbible.com/2081-Coin-Drop.html
- `noise-sound-bible-0018`: Title: UFO Landing | License: Attribution 3.0 | Recorded by Sonidor | http://soundbible.com/2063-UFO-Landing.html
- `noise-sound-bible-0019`: Title: Dialing Phone Number | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/418-Dialing-Phone-Number.html
- `noise-sound-bible-0020`: Title: Dial Tone | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1070-Dial-Tone.html
- `noise-sound-bible-0021`: Title: Dishwasher | License: Public Domain | Recorded by stephan | http://soundbible.com/1667-Dishwasher.html
- `noise-sound-bible-0022`: Title: Dove | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1850-Dove.html
- `noise-sound-bible-0023`: Title: Eat Chips | License: Attribution 3.0 | Recorded by Caroline Ford | http://soundbible.com/912-Eat-Chips.html
- `noise-sound-bible-0024`: Title: Eating | License: Attribution 3.0 | Recorded by Caroline Ford | http://soundbible.com/976-Eating.html
- `noise-sound-bible-0025`: Title: Electrical Sweep | License: Public Domain | Recorded by Sweeper | http://soundbible.com/1795-Electrical-Sweep.html
- `noise-sound-bible-0026`: Title: Eye Poke | License: Attribution 3.0 | Recorded by Klocko | http://soundbible.com/2048-Eye-Poke.html
- `noise-sound-bible-0027`: Title: Falcon | License: Attribution 3.0 | Recorded by Mark Mattingly | http://soundbible.com/1974-Falcon.html
- `noise-sound-bible-0028`: Title: Fax Machine | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/851-Fax-Machine.html
- `noise-sound-bible-0029`: Title: Finger Snapping | License: Public Domain | Recorded by Maddie Fix | http://soundbible.com/1978-Finger-Snapping.html
- `noise-sound-bible-0030`: Title: Fire Truck Siren | License: Attribution 3.0 | Recorded by FiremanSam | http://soundbible.com/1511-Fire-Truck-Siren.html
- `noise-sound-bible-0031`: Title: Football Crowd | License: Attribution 3.0 | Recorded by GoGo | http://soundbible.com/1882-Football-Crowd.html
- `noise-sound-bible-0032`: Title: Footsteps On Cement | License: Public Domain | Recorded by Tim Fryer | http://soundbible.com/2057-Footsteps-On-Cement.html
- `noise-sound-bible-0033`: Title: Frying Chicken | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1482-Frying-Chicken.html
- `noise-sound-bible-0034`: Title: Gun Battle Sound | About: Guns bullet flybysricochets distant artillery explosions | License: Attribution 3.0 | Recorded by ReamProductions | http://soundbible.com/2078-Gun-Battle-Sound.html
- `noise-sound-bible-0035`: Title: Hammering | License: Public Domain | Recorded by Lisa Redfern | http://soundbible.com/2082-Hammering.html
- `noise-sound-bible-0036`: Title: Helicopter Approach | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/2074-Helicopter-Approach.html
- `noise-sound-bible-0037`: Title: Hole Punch | License: Attribution 3.0 | Recorded by Simon Craggs | http://soundbible.com/1969-Hole-Punch.html
- `noise-sound-bible-0038`: Title: Home Phone Ringing | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/315-Home-Phone-Ringing.html
- `noise-sound-bible-0039`: Title: DTMF Tones | License: Public Domain | Recorded by KevanGC | http://soundbible.com/1573-DTMF-Tones.html
- `noise-sound-bible-0040`: Title: Large Chains | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1101-Large-Chains.html
- `noise-sound-bible-0041`: Title: Mallard Duck Quacking | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1862-Mallard-Duck-Quacking.html
- `noise-sound-bible-0042`: Title: Metal Gong 1 | License: Attribution 3.0 | Recorded by Dianakc | http://soundbible.com/2062-Metal-Gong-1.html
- `noise-sound-bible-0043`: Title: Modem | About: A modem or fax machine noise. | License: Public Domain | Recorded by KP | http://soundbible.com/1701-Modem.html
- `noise-sound-bible-0044`: Title: Mosquito Ringtone | License: Public Domain | Recorded by KevanGC | http://soundbible.com/1591-Mosquito-Ringtone.html
- `noise-sound-bible-0045`: Title: Annoying Speaker Pulsing | License: Public Domain | Recorded by Ethan Buck | http://soundbible.com/2085-Annoying-Speaker-Pulsing.html
- `noise-sound-bible-0046`: Title: MP5 SMG 9mm | License: Attribution 3.0 | Recorded by gunguru | http://soundbible.com/2091-MP5-SMG-9mm.html
- `noise-sound-bible-0047`: Title: Neighborhood Dogs Barking | License: Attribution 3.0 | Recorded by Ca9 | http://soundbible.com/1514-Neighborhood-Dogs-Barking.html
- `noise-sound-bible-0048`: Title: Night Rain In Russian City | License: Attribution 3.0 | Recorded by Alexander Tram | http://soundbible.com/2059-Night-Rain-In-Russian-City.html
- `noise-sound-bible-0049`: Title: Crickets Chirping At Night | License: Public Domain | Recorded by Lisa Redfern | http://soundbible.com/2083-Crickets-Chirping-At-Night.html
- `noise-sound-bible-0050`: Title: Page Turn | License: Attribution 3.0 | Recorded by Mark DiAngelo | http://soundbible.com/2066-Page-Turn.html
- `noise-sound-bible-0051`: Title: Pen Clicking | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/835-Pen-Clicking.html
- `noise-sound-bible-0052`: Title: Phone Dialing With Dialtone | License: Public Domain | Recorded by KevanGC | http://soundbible.com/1560-Phone-Dialing-With-Dialtone.html
- `noise-sound-bible-0053`: Title: Phone Off Hook | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1091-Phone-Off-Hook.html
- `noise-sound-bible-0054`: Title: Phone Ringing 8x | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1869-Phone-Ringing-8x.html
- `noise-sound-bible-0055`: Title: Phone Ringing | License: Attribution 3.0 | Recorded by acclivity | http://soundbible.com/1518-Phone-Ringing.html
- `noise-sound-bible-0056`: Title: Phone Vibrating | License: Attribution 3.0 | Recorded by Sound Explorer | http://soundbible.com/1994-Phone-Vibrating.html
- `noise-sound-bible-0057`: Title: Piano Breaking | License: Attribution 3.0 | Recorded by Brandondorf | http://soundbible.com/2086-Piano-Breaking.html
- `noise-sound-bible-0058`: Title: Pin Dropping | License: Attribution 3.0 | Recorded by Brian Rocca | http://soundbible.com/1992-Pin-Dropping.html
- `noise-sound-bible-0060`: Title: Railroad Crossing Bell | License: Attribution 3.0 | Recorded by Brylon Terry | http://soundbible.com/2070-Railroad-Crossing-Bell.html
- `noise-sound-bible-0061`: Title: Rain Inside House | License: Attribution 3.0 | Recorded by Mark DiAngelo | http://soundbible.com/2065-Rain-Inside-House.html
- `noise-sound-bible-0062`: Title: Rain | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1158-Rain.html
- `noise-sound-bible-0063`: Title: Record Player Static | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1674-Record-Player-Static.html
- `noise-sound-bible-0064`: Title: Rockslide Small | License: Attribution 3.0 | Recorded by Sound Explorer | http://soundbible.com/1987-Rockslide-Small.html
- `noise-sound-bible-0065`: Title: RPG Plus Shrapnel | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/2075-RPG-Plus-Shrapnel.html
- `noise-sound-bible-0066`: Title: Rustle | License: Attribution 3.0 | Recorded by Caroline Ford | http://soundbible.com/895-Rustle.html
- `noise-sound-bible-0067`: Title: School Fire Alarm | License: Attribution 3.0 | Recorded by Cullen Card | http://soundbible.com/2022-School-Fire-Alarm.html
- `noise-sound-bible-0068`: Title: Sharpen Knife | License: Attribution 3.0 | Recorded by J Bravo | http://soundbible.com/2025-Sharpen-Knife.html
- `noise-sound-bible-0069`: Title: Shooting Star | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1744-Shooting-Star.html
- `noise-sound-bible-0070`: Title: Short Dial Tone | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1118-Short-Dial-Tone.html
- `noise-sound-bible-0071`: Title: Silly Farts | Recorded by Joe | License: Attribution 3.0 | http://soundbible.com/2088-Silly-Farts.html
- `noise-sound-bible-0072`: Title: Skype Feedback | License: Public Domain | Recorded by ezwa | http://soundbible.com/1349-Skype-Feedback.html
- `noise-sound-bible-0073`: Title: Sqeaking Door | License: Attribution 3.0 | Recorded by Sarasprella | http://soundbible.com/1870-Sqeaking-Door.html
- `noise-sound-bible-0074`: Title: Stapling Paper | License: Public Domain | Recorded by earthcalling | http://soundbible.com/1537-Stapling-Paper.html
- `noise-sound-bible-0075`: Title: Sunday Church Ambiance | License: Public Domain | Recorded by lezer | http://soundbible.com/1264-Sunday-Church-Ambiance.html
- `noise-sound-bible-0076`: Title: Telephone Ring | License: Attribution 3.0 | Recorded by transitking | http://soundbible.com/1411-Telephone-Ring.html
- `noise-sound-bible-0077`: Title: Temple Bell | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1531-Temple-Bell.html
- `noise-sound-bible-0078`: Title: Thunder Sound FX | License: Attribution 3.0 | Recorded by Grant Evans | http://soundbible.com/2053-Thunder-Sound-FX.html
- `noise-sound-bible-0079`: Title: Thunder Strike 1 | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/2015-Thunder-Strike-1.html
- `noise-sound-bible-0080`: Title: Triangle Dinner Bell | License: Attribution 3.0 | Recorded by CowBoyTyrone | http://soundbible.com/1525-Triangle-Dinner-Bell.html
- `noise-sound-bible-0081`: Title: Truck Idle And Pull Off | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1116-Truck-Idle-And-Pull-Off.html
- `noise-sound-bible-0082`: Title: Warbling Vireo | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1846-Warbling-Vireo.html
- `noise-sound-bible-0083`: Title: Winchester 1873 Single Shots | License: Attribution 3.0 | Recorded by Grant Evans | http://soundbible.com/2071-Winchester-1873-Single-Shots.html
- `noise-sound-bible-0084`: Title: Wind | License: Public Domain | Recorded by Stilgar | http://soundbible.com/1247-Wind.html
- `noise-sound-bible-0085`: Title: Woop Woop | License: Attribution 3.0 | Recorded by Mike Koenig | http://soundbible.com/1377-Woop-Woop.html
- `noise-sound-bible-0086`: Title: Woosh | License: Attribution 3.0 | Recorded by Mark DiAngelo | http://soundbible.com/2068-Woosh.html
- Unmatched in upstream `noise/sound-bible/LICENSE`: `noise-sound-bible-0000`

### 3b. Matched `music/rfm` Track Attributions (CC-BY-3.0, Kevin MacLeod / Incompetech)

- `music-rfm-0000`: "8bit Dungeon Boss" (by Kevin MacLeod)
- `music-rfm-0001`: "Airport Lounge" (by Kevin MacLeod)
- `music-rfm-0002`: "Aitech" (by Kevin MacLeod)
- `music-rfm-0003`: "Ambler" (by Kevin MacLeod)
- `music-rfm-0004`: "As I Figure" (by Kevin MacLeod)
- `music-rfm-0005`: "Babylon" (by Kevin MacLeod)
- `music-rfm-0006`: "Backed Vibes" (by Kevin MacLeod)
- `music-rfm-0009`: "Bass Walker" (by Kevin MacLeod)
- `music-rfm-0010`: "Beach Bum" (by Kevin MacLeod)
- `music-rfm-0011`: "Bet You Can ver 2" (by Kevin MacLeod)
- `music-rfm-0012`: "Big Rock" (by Kevin MacLeod)
- `music-rfm-0013`: "Blipotron" (by Kevin MacLeod)
- `music-rfm-0014`: "Blue Scorpion" (by Kevin MacLeod)
- `music-rfm-0015`: "Breakdown" (by Kevin MacLeod)
- `music-rfm-0016`: "Broken Reality" (by Kevin MacLeod)
- `music-rfm-0017`: "Cephalopod" (by Kevin MacLeod)
- `music-rfm-0019`: "Cipher2" (by Kevin MacLeod)
- `music-rfm-0020`: "Club Diver" (by Kevin MacLeod)
- `music-rfm-0021`: "Cold Funk" (by Kevin MacLeod)
- `music-rfm-0022`: "Cool Blast" (by Kevin MacLeod)
- `music-rfm-0023`: "Cool Hard Facts" (by Kevin MacLeod)
- `music-rfm-0024`: "Cool Vibes" (by Kevin MacLeod)
- `music-rfm-0025`: "Corncob" (by Kevin MacLeod)
- `music-rfm-0027`: "Cut and Dry" (by Kevin MacLeod)
- `music-rfm-0028`: "Cut and Run" (by Kevin MacLeod)
- `music-rfm-0029`: "Cut Trance" (by Kevin MacLeod)
- `music-rfm-0030`: "Dance Monster" (by Kevin MacLeod)
- `music-rfm-0031`: "Dances and Dames" (by Kevin MacLeod)
- `music-rfm-0032`: "DD Groove" (by Kevin MacLeod)
- `music-rfm-0033`: "Dead Drop" (by Kevin MacLeod)
- `music-rfm-0034`: "Deliberate Thought" (by Kevin MacLeod)
- `music-rfm-0035`: "Dirt Rhodes" (by Kevin MacLeod)
- `music-rfm-0037`: "Double O" (by Kevin MacLeod)
- `music-rfm-0038`: "EDM Detection Mode" (by Kevin MacLeod)
- `music-rfm-0039`: "Eighties Action" (by Kevin MacLeod)
- `music-rfm-0040`: "Electrodoodle" (by Kevin MacLeod)
- `music-rfm-0041`: "Electro Sketch" (by Kevin MacLeod)
- `music-rfm-0042`: "El Magicia" (by Kevin MacLeod)
- `music-rfm-0043`: "Exhilarate" (by Kevin MacLeod)
- `music-rfm-0044`: "Exit the Premises" (by Kevin MacLeod)
- `music-rfm-0045`: "Faster Does It" (by Kevin MacLeod)
- `music-rfm-0046`: "Feelin Good" (by Kevin MacLeod)
- `music-rfm-0047`: "Future Cha Cha" (by Kevin MacLeod)
- `music-rfm-0048`: "Gearhead" (by Kevin MacLeod)
- `music-rfm-0049`: "George Street Shuffle" (by Kevin MacLeod)
- `music-rfm-0050`: "Go Cart" (by Kevin MacLeod)
- `music-rfm-0051`: "Groove Grove" (by Kevin MacLeod)
- `music-rfm-0052`: "Half Bit" (by Kevin MacLeod)
- `music-rfm-0053`: "Happy Bee" (by Kevin MacLeod)
- `music-rfm-0054`: "Hep Cats" (by Kevin MacLeod)
- `music-rfm-0055`: "Highlight Reel" (by Kevin MacLeod)
- `music-rfm-0056`: "Hot Swing" (by Kevin MacLeod)
- `music-rfm-0057`: "How it Begins" (by Kevin MacLeod)
- `music-rfm-0058`: "Hustle" (by Kevin MacLeod)
- `music-rfm-0059`: "Hypnothis" (by Kevin MacLeod)
- `music-rfm-0060`: "Ice Flow" (by Kevin MacLeod)
- `music-rfm-0061`: "I Feel You" (by Kevin MacLeod)
- `music-rfm-0062`: "I Knew a Guy" (by Kevin MacLeod)
- `music-rfm-0063`: "Iron Bacon" (by Kevin MacLeod)
- `music-rfm-0064`: "Itty Bitty 8 Bit" (by Kevin MacLeod)
- `music-rfm-0065`: "Jaunty Gumption" (by Kevin MacLeod)
- `music-rfm-0066`: "Kick Shock" (by Kevin MacLeod)
- `music-rfm-0067`: "Killing Time" (by Kevin MacLeod)
- `music-rfm-0068`: "Klockworx" (by Kevin MacLeod)
- `music-rfm-0069`: "Kool Kats" (by Kevin MacLeod)
- `music-rfm-0070`: "Last Kiss Goodnight" (by Kevin MacLeod)
- `music-rfm-0072`: "Level Up" (by Kevin MacLeod)
- `music-rfm-0073`: "Lightless Dawn" (by Kevin MacLeod)
- `music-rfm-0074`: "Local Forecast" (by Kevin MacLeod)
- `music-rfm-0075`: "Long Stroll" (by Kevin MacLeod)
- `music-rfm-0076`: "Long Time Coming" (by Kevin MacLeod)
- `music-rfm-0077`: "Malt Shop Bop" (by Kevin MacLeod)
- `music-rfm-0078`: "Matt's Blues" (by Kevin MacLeod)
- `music-rfm-0080`: "Mining by Moonlight" (by Kevin MacLeod)
- `music-rfm-0081`: "Misuse" (by Kevin MacLeod)
- `music-rfm-0082`: "Motherlode" (by Kevin MacLeod)
- `music-rfm-0083`: "Motivator" (by Kevin MacLeod)
- `music-rfm-0084`: "Move Forward" (by Kevin MacLeod)
- `music-rfm-0085`: "MTA" (by Kevin MacLeod)
- `music-rfm-0086`: "Neolith" (by Kevin MacLeod)
- `music-rfm-0087`: "Neo Western" (by Kevin MacLeod)
- `music-rfm-0088`: "New Friendly" (by Kevin MacLeod)
- `music-rfm-0089`: "Nile's Blues" (by Kevin MacLeod)
- `music-rfm-0091`: "One Sly Move" (by Kevin MacLeod)
- `music-rfm-0092`: "On the Ground" (by Kevin MacLeod)
- `music-rfm-0093`: "Opportunity Walks" (by Kevin MacLeod)
- `music-rfm-0094`: "Ouroboros" (by Kevin MacLeod)
- `music-rfm-0095`: "Pamgaea" (by Kevin MacLeod)
- `music-rfm-0096`: "Phat Sketch" (by Kevin MacLeod)
- `music-rfm-0097`: "Pilot Error" (by Kevin MacLeod)
- `music-rfm-0098`: "Pinball Spring" (by Kevin MacLeod)
- `music-rfm-0099`: "Porch Blues" (by Kevin MacLeod)
- `music-rfm-0100`: "Presenterator" (by Kevin MacLeod)
- `music-rfm-0101`: "Pump Sting" (by Kevin MacLeod)
- `music-rfm-0102`: "Pure Attitude" (by Kevin MacLeod)
- `music-rfm-0103`: "Raw" (by Kevin MacLeod)
- `music-rfm-0104`: "Ready Aim Fire" (by Kevin MacLeod)
- `music-rfm-0105`: "Reformat" (by Kevin MacLeod)
- `music-rfm-0106`: "RetroFuture Clean" (by Kevin MacLeod)
- `music-rfm-0107`: "Rhinoceros" (by Kevin MacLeod)
- `music-rfm-0108`: "Riptide" (by Kevin MacLeod)
- `music-rfm-0109`: "Rocket" (by Kevin MacLeod)
- `music-rfm-0110`: "Rock on Chicago" (by Kevin MacLeod)
- `music-rfm-0111`: "Rock Over London" (by Kevin MacLeod)
- `music-rfm-0112`: "Rollin at 5" (by Kevin MacLeod)
- `music-rfm-0113`: "Sax Rock and Roll" (by Kevin MacLeod)
- `music-rfm-0114`: "Secrets of the Schoolyard" (by Kevin MacLeod)
- `music-rfm-0115`: "Severe Tire Damage" (by Kevin MacLeod)
- `music-rfm-0116`: "Shiny Tech2" (by Kevin MacLeod)
- `music-rfm-0117`: "Show Your Moves" (by Kevin MacLeod)
- `music-rfm-0118`: "Sidewalk Shade" (by Kevin MacLeod)
- `music-rfm-0120`: "Slow Burn" (by Kevin MacLeod)
- `music-rfm-0122`: "Space Fighter Loop" (by Kevin MacLeod)
- `music-rfm-0123`: "Spacial Harvest" (by Kevin MacLeod)
- `music-rfm-0124`: "Summon the Rawk" (by Kevin MacLeod)
- `music-rfm-0125`: "Sunflower Dance Party" (by Kevin MacLeod)
- `music-rfm-0126`: "Super Friendly" (by Kevin MacLeod)
- `music-rfm-0128`: "Sweeter Vermouth" (by Kevin MacLeod)
- `music-rfm-0129`: "Take the Lead" (by Kevin MacLeod)
- `music-rfm-0130`: "Tech Talk" (by Kevin MacLeod)
- `music-rfm-0131`: "Theme for Harold var 3" (by Kevin MacLeod)
- `music-rfm-0132`: "The Way Out" (by Kevin MacLeod)
- `music-rfm-0133`: "Thinking Out Loud" (by Kevin MacLeod)
- `music-rfm-0134`: "Tranquility" (by Kevin MacLeod)
- `music-rfm-0135`: "Trips It" (by Kevin MacLeod)
- `music-rfm-0136`: "Twisted" (by Kevin MacLeod)
- `music-rfm-0137`: "Ultralounge" (by Kevin MacLeod)
- `music-rfm-0139`: "Vegas Glitz" (by Kevin MacLeod)
- `music-rfm-0140`: "Vibe Ace" (by Kevin MacLeod)
- `music-rfm-0141`: "Video Dungeon Crawl" (by Kevin MacLeod)
- `music-rfm-0142`: "Wah Game Loop" (by Kevin MacLeod)
- `music-rfm-0143`: "Welcome to the Show" (by Kevin MacLeod)
- `music-rfm-0146`: "Zap Beat" (by Kevin MacLeod)
