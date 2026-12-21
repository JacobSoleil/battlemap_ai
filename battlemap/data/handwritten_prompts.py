"""Held-out evaluation prompts written by hand (NOT produced by the template grammar).

Format: (text, setting, set_of_flags_that_are_true).  Many use wording that never appears in the
training lexicon, a few contain typos, and several contain negations, so this set measures
generalisation rather than memorisation of templates.
"""
P = [
 # plains
 ("A wide grassy meadow with a gentle stream running through it", "plains", {"river"}),
 ("Open farmland, a dusty track and one lonely farmhouse", "plains", {"road", "building"}),
 ("Rolling green hills with a small pond in the middle", "plains", {"lake"}),
 ("Bandit ambush on a country road across a grassy plain", "plains", {"road"}),
 ("Barren windswept steppe with nothing on it", "plains", {"sparse"}),
 ("Plains with no roads and a single cottage", "plains", {"building"}),
 ("Field battle by a river, stone bridge in the middle", "plains", {"river", "bridge"}),
 # forest
 ("Dense pine forest, narrow dirt trail, a hunter's cabin", "forest", {"road", "building", "dense"}),
 ("Goblin ambush on a forest road", "forest", {"road"}),
 ("Rickety rope bridge over a rushing river deep in the woods", "forest", {"river", "bridge"}),
 ("Thick tangled woodland with a little lake", "forest", {"lake", "dense"}),
 ("Forest clearing without any river but with a pond", "forest", {"lake"}),
 ("Moonlit grove with crates and barrels left by smugglers", "forest", {"clutter"}),
 ("A forrest with a rivr and a woden bridge", "forest", {"river", "bridge"}),
 # swamp
 ("Foggy bog with a stagnant pond and a few huts on stilts", "swamp", {"lake", "building"}),
 ("Murky marshland, overgrown and crowded with reeds", "swamp", {"dense"}),
 ("Wetlands with a slow creek and a rotten footbridge", "swamp", {"river", "bridge"}),
 ("Mosquito-ridden fen, no roads, no buildings, just mud", "swamp", set()),
 ("Swamp witch's shack beside a trail through the mire", "swamp", {"building", "road"}),
 ("Sinking bayou with a wooden shack and debris floating around", "swamp", {"building", "clutter"}),
 ("Peat bog with a long winding stream", "swamp", {"river"}),
 # desert
 ("An oasis in the desert surrounded by dunes and a small pond", "desert", {"lake"}),
 ("Sun-baked sand dunes, empty and desolate", "desert", {"sparse"}),
 ("Desert caravan stop with a mud hut and scattered crates", "desert", {"building", "clutter"}),
 ("Dry canyon floor with a dried-out river bed", "desert", {"river"}),
 ("Scorching badlands with a dusty trail", "desert", {"road"}),
 ("Sandy wastes with a ruined watchtower and a road", "desert", {"building", "road"}),
 ("Desert with no water at all, just dunes", "desert", set()),
 # tundra
 ("Frozen tundra with scattered boulders and a frozen lake", "tundra", {"lake"}),
 ("Arctic snowfield, bare and empty", "tundra", {"sparse"}),
 ("Snowy hills with a trapper's lodge and a sled track", "tundra", {"building", "road"}),
 ("Glacier crossing with a narrow rope bridge over an icy river", "tundra", {"river", "bridge"}),
 ("Blizzard on the ice plains, a lone hut", "tundra", {"building"}),
 ("Winter landscape without roads or houses", "tundra", set()),
 ("Frozen creek winding through a snowy field", "tundra", {"river"}),
 # volcano
 ("Volcano crater with a river of lava and a stone bridge", "volcano", {"river", "bridge"}),
 ("Ashen volcanic slopes with rubble and boulders everywhere", "volcano", {"clutter"}),
 ("Lava field with a narrow path through the ash", "volcano", {"road"}),
 ("Smouldering caldera with a lava lake in the middle", "volcano", {"lake"}),
 ("Obsidian wastes, barren and empty", "volcano", {"sparse"}),
 ("Fire cult outpost on a volcano with a few huts", "volcano", {"building"}),
 ("Volcanic island with lava streams and a rope bridge", "volcano", {"river", "bridge"}),
 # cave
 ("Winding cave system with an underground river", "cave", {"river"}),
 ("Spider-infested cavern with webs and an underground lake", "cave", {"lake"}),
 ("Mine tunnels full of crates, barrels and broken carts", "cave", {"clutter"}),
 ("Crowded twisting caves packed with stalagmites", "cave", {"dense"}),
 ("Grotto with a rope bridge over a stream", "cave", {"river", "bridge"}),
 ("Big empty cavern, nothing in it", "cave", {"sparse"}),
 ("Natural caves without any water", "cave", set()),
 # dungeon
 ("Dark dungeon with many small rooms and crates piled against the walls", "dungeon", {"clutter", "dense"}),
 ("Crypt with a collapsed ceiling, rubble and pillars", "dungeon", {"clutter"}),
 ("Catacombs with a flooded passage and a stone bridge", "dungeon", {"river", "bridge"}),
 ("Prison cells and a long corridor", "dungeon", set()),
 ("Sparse tomb with only a couple of chambers", "dungeon", {"sparse"}),
 ("Underground temple with a pool of water in the central hall", "dungeon", {"lake"}),
 ("Wizard's vault, packed with boxes and junk", "dungeon", {"clutter", "dense"}),
 # tavern
 ("Crowded tavern common room with barrels everywhere", "tavern", {"clutter", "dense"}),
 ("A quiet empty inn late at night", "tavern", {"sparse"}),
 ("Saloon brawl in a packed room with crates stacked by the bar", "tavern", {"clutter", "dense"}),
 ("Roadside alehouse", "tavern", set()),
 ("Pub with no clutter, clean floors", "tavern", set()),
 ("Dockside tavern full of barrels and boxes", "tavern", {"clutter"}),
 ("Taproom with only a few tables", "tavern", {"sparse"}),
 # village
 ("Quiet village with a market square and cobblestone streets", "village", {"road"}),
 ("Hamlet on a river with a wooden bridge", "village", {"river", "bridge"}),
 ("Farming village with a pond and several cottages", "village", {"lake", "building"}),
 ("Bustling trading post stacked with crates and barrels", "village", {"clutter"}),
 ("Small town, crowded streets, no river", "village", {"road", "dense"}),
 ("Sleepy settlement with a barn and a dirt road", "village", {"building", "road"}),
 ("Burned village with rubble and debris scattered about", "village", {"clutter"}),
 # ruins
 ("Ruined castle courtyard overgrown with trees, rubble everywhere", "ruins", {"clutter", "dense"}),
 ("Ancient temple ruins beside a river", "ruins", {"river"}),
 ("Crumbling fort with a broken road leading up to it", "ruins", {"road", "building"}),
 ("Collapsed tower in an empty field of rubble", "ruins", {"building", "clutter", "sparse"}),
 ("Overgrown ruins with a stone bridge across a stream", "ruins", {"river", "bridge", "dense"}),
 ("Abandoned keep with a moat-like lake", "ruins", {"lake", "building"}),
 ("Ruins without any roads", "ruins", set()),
]
