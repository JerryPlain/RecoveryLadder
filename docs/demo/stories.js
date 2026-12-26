// The failures of the comparison, task by task: what they are called, where the camera stands, how fast the clock runs, and what happens from which
// step on, written after watching the recordings. Each task has a failure that one correction rescues; all but the bowl have a second one, after two
// things have traded places. The counts are those of results/askew_val.csv and results/after_the_stop.csv.
const done = (n) => `Done, after ${n === 1 ? "one correction" : `${n} corrections`}.`;
const fixed = "Five steps are changed, by ";

export const STORIES = {
  t0: {
    asked: "Open the middle drawer.",
    line: "fails twice, for two different reasons.",
    rows: [
      {
        about: "The cabinet stands where it always does, but the hand comes in <b>2&nbsp;cm</b> off and opens the wrong drawer.",
        rescued: { policy: [0, 127], correct: [93, 127] },
        view: { position: [0.5, 0.72, 1.46], target: [-0.03, -0.11, 1.03] },
        // the clock: to this step, in so many seconds. It waits where the ways part, and hurries once nothing new happens
        clock: [[54, 1.9], [54, 1.5], [104, 3.8], [140, 2], [300, 1.2], [300, 1.8]],
        astray: 46, // for so many steps the way of the hand without help is drawn next to the corrected one
        say: {
          policy: [[0, "π0.5 reaches for the drawer."], [54, "The hand sinks a little too low."], [100, "It takes the bottom handle."], [112, "It opens the wrong drawer."]],
          correct: [[0, "π0.5 reaches for the drawer."], [54, `${fixed}2 cm.`], [59, "Then π0.5 goes on by itself."], [74, "It opens the middle drawer."], [98, done(1)]],
        },
      },
      {
        title: "The cabinet has moved",
        about: "It has traded places with the wine rack. The hand still goes to the old place, <b>30&nbsp;cm</b> from the drawer.",
        rescued: { policy: [0, 20], correct: [0, 20], agent: [17, 20] },
        view: { position: [0.44, 0.93, 1.62], target: [-0.13, -0.15, 1.03] },
        clock: [[87, 2.4], [87, 2.4], [324, 10.5], [600, 1.6], [600, 5]],
        moved: [{ body: "wooden_cabinet", was: "the drawers were here", is: "now they are here" }],
        seen: { until: 285, says: "measured: the handle is here" },
        say: {
          policy: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, "It waits where the drawer used to be."], [599, "600 steps, and still there."]],
          correct: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, (n) => `${n} corrections. The hand stays close to the old place.`], [299, (n) => `${n} corrections, and still at the old place.`]],
          agent: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, "It looks, and measures where the handle is now."], [130, "It goes there."], [196, "It pulls. The handle slips out."], [221, "It looks again, and comes in flatter."], [265, "This time the handle holds."], [324, "Done. It looked, tried, and tried again."]],
        },
      },
    ],
  },
  t9: {
    asked: "Put the wine bottle on the rack.",
    line: "fails twice, for two different reasons.",
    rows: [
      {
        about: "The hand comes down <b>4&nbsp;cm</b> too low, tips the bottle over, and closes on nothing.",
        rescued: { policy: [0, 144], correct: [87, 144] },
        view: { position: [0.42, 0.66, 1.5], target: [-0.19, -0.13, 1.07] },
        clock: [[64, 2.2], [64, 1.5], [127, 5], [300, 3.2], [300, 1.8]],
        astray: 24,
        say: {
          policy: [[0, "π0.5 goes down to the bottle."], [64, "The hand sinks too low."], [72, "It tips the bottle over."], [84, "It closes on nothing."], [96, "It goes on trying."], [250, "It lifts the bottle at last."], [276, "And drops it."]],
          correct: [[0, "π0.5 goes down to the bottle."], [64, `${fixed}4 cm.`], [69, "Then π0.5 goes on by itself."], [78, "It closes on the neck, and lifts."], [102, "It carries the bottle to the rack."], [126, done(1)]],
        },
      },
      {
        title: "The bottle and the rack have moved",
        about: "They have traded places with the bowl and the cabinet. The hand knocks the bottle over.",
        rescued: { policy: [0, 20], correct: [0, 20], agent: [12, 20] },
        view: { position: [0.62, 0.86, 1.68], target: [-0.1, -0.14, 1.12] },
        clock: [[82, 2.4], [82, 2.4], [416, 14], [600, 1.4], [600, 5]],
        moved: [{ body: "wine_rack", was: "the rack was here", is: "now the rack is here" }, { body: "wine_bottle", was: "the bottle was here" }],
        seen: { until: 260, says: "measured: the bottle is here" },
        say: {
          policy: [[0, "π0.5 reaches for the bottle."], [56, "Small corrections begin."], [76, "The bottle tips over."], [92, "It closes on nothing."], [108, "It goes to the rack with an empty hand."], [599, "600 steps, and the bottle still lies there."]],
          correct: [[0, "π0.5 reaches for the bottle."], [56, "Small corrections begin."], [76, "The bottle tips over."], [92, "It closes on nothing."], [108, (n) => `${n} corrections. The hand is empty.`], [299, (n) => `${n} corrections, and the bottle still lies there.`]],
          agent: [[0, "π0.5 reaches for the bottle."], [56, "Small corrections begin."], [76, "The bottle tips over."], [82, "It looks, and goes above the table."], [131, "It measures the bottle: it is lying down."], [146, "It closes too high, on nothing."], [167, "It tries the neck, and gets stuck."], [211, "It looks again from above."], [238, "It goes all the way down."], [262, "This time it holds the bottle."], [312, "It carries the bottle to the rack."], [365, "It puts it down, and lets go."], [415, "Done. It looked, tried, and tried again."]],
        },
      },
    ],
  },
  t5: {
    asked: "Push the plate to the front of the stove.",
    line: "fails twice, for two different reasons.",
    rows: [
      {
        about: "The hand stops <b>9&nbsp;cm</b> above the table, and later goes on without the plate.",
        rescued: { policy: [0, 119], correct: [51, 119] },
        view: { position: [0.6, 0.4, 1.66], target: [-0.06, 0.05, 0.98] },
        clock: [[60, 2.1], [60, 1.5], [189, 7.5], [300, 3], [300, 1.8]],
        astray: 60,
        say: {
          policy: [[0, "π0.5 reaches for the plate."], [48, "The hand waits above it."], [132, "It comes down on the plate."], [146, "It goes on without the plate."], [272, "It pushes, with nothing in front of it."], [299, "300 steps, and the plate is where it was."]],
          correct: [[0, "π0.5 reaches for the plate."], [48, "The hand waits above it."], [60, `${fixed}4 cm.`], [65, "Then π0.5 goes on by itself."], [78, "It comes down at the edge of the plate."], [90, "It pushes the plate to the stove."], [188, done(1)]],
        },
      },
      {
        title: "The plate has moved",
        about: "It has traded places with the wine bottle, <b>27&nbsp;cm</b> away. The hand starts right above it, and still goes to the old place.",
        rescued: { policy: [0, 20], correct: [0, 20], agent: [11, 20] },
        view: { position: [0.4, 0.34, 1.96], target: [-0.12, 0.03, 0.97] },
        clock: [[62, 2], [62, 2.4], [156, 6], [300, 4], [600, 2.5], [600, 5]],
        moved: [{ body: "plate", was: "the plate was here", is: "now it is here" }],
        seen: { until: 118, says: "measured: the plate is here" },
        say: {
          policy: [[0, "The hand starts above the plate."], [30, "Small corrections begin."], [42, "It goes where the plate used to be."], [62, "It stays around the old place."], [158, "It takes the bottle, and pushes that."], [210, "It lets go, and tries again."], [599, "600 steps, and the plate has not moved."]],
          correct: [[0, "The hand starts above the plate."], [30, "Small corrections begin."], [42, "It goes where the plate used to be."], [62, (n) => `${n} corrections. The hand stays far from the plate.`], [299, (n) => `${n} corrections, and the plate has not moved.`]],
          agent: [[0, "The hand starts above the plate."], [30, "Small corrections begin."], [42, "It goes where the plate used to be."], [62, "It measures where the plate is, and goes there."], [90, "It goes down to the rim, and closes on it."], [118, "It lifts the plate."], [135, "It carries the plate to the stove."], [156, "Done, at the first try."]],
        },
      },
    ],
  },
  t3: {
    asked: "Open the top drawer and put the bowl inside.",
    line: "forgets the first half.",
    rows: [
      {
        about: "The hand goes for the bowl first, and puts it on top of the closed cabinet.",
        rescued: { policy: [0, 160], correct: [32, 160] },
        view: { position: [0.62, 0.78, 1.6], target: [-0.03, -0.09, 1.06] },
        clock: [[16, 1], [16, 1.6], [200, 10], [300, 1.6], [300, 1.8]],
        astray: 40,
        say: {
          policy: [[0, "π0.5 sets off."], [16, "It goes down to the bowl. The drawer is shut."], [56, "It lifts the bowl."], [104, "It puts the bowl on top of the cabinet."], [136, "The drawer was never opened."]],
          correct: [[0, "π0.5 sets off."], [16, `${fixed}9 cm.`], [21, "Now π0.5 goes to the drawer first."], [52, "It opens the top drawer."], [82, "It goes back for the bowl."], [134, "It carries the bowl to the drawer."], [199, done(1)]],
        },
      },
      {
        title: "The bowl has moved",
        about: "It has traded places with the cream cheese, <b>14&nbsp;cm</b> away. π0.5 finds it all the same, in <b>20 of 20</b> episodes: nothing to rescue, no agent needed.",
      },
    ],
  },
};
