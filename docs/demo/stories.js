// The failures of the comparison, task by task: what they are called, where the camera stands, how fast the clock runs, and what happens from which
// step on, written after watching the recordings. Each task has a failure that one correction rescues; all but the bowl have a second one, after two
// things have traded places. The counts are those of results/askew_val.csv and results/after_the_stop.csv.
const done = (n) => `The task is done after ${n === 1 ? "one correction" : `${n} corrections`}.`;
const fixed = "One correction shifts the hand by ";

export const STORIES = {
  t0: {
    asked: "Open the middle drawer.",
    line: "fails in both scenes below.",
    rows: [
      {
        about: "The hand arrives <b>2&nbsp;cm</b> off target and opens the wrong drawer.",
        rescued: { policy: [0, 127], correct: [93, 127] },
        view: { position: [0.5, 0.72, 1.46], target: [-0.03, -0.11, 1.03] },
        // the clock: to this step, in so many seconds. It waits where the ways part, and hurries once nothing new happens
        clock: [[54, 1.9], [54, 1.5], [104, 3.8], [140, 2], [300, 1.2], [300, 1.8]],
        astray: 46, // for so many steps the way of the hand without help is drawn next to the corrected one
        say: {
          policy: [[0, "π0.5 reaches for the drawer."], [54, "The hand moves a little too low."], [100, "It grasps the handle of the bottom drawer."], [112, "It opens the wrong drawer."]],
          correct: [[0, "π0.5 reaches for the drawer."], [54, `${fixed}2 cm.`], [59, "Then π0.5 goes on by itself."], [74, "It opens the middle drawer."], [98, done(1)]],
        },
      },
      {
        title: "The cabinet has been moved",
        about: "It has swapped places with the wine rack. The hand still goes to the old place, <b>30&nbsp;cm</b> from the drawer.",
        rescued: { policy: [0, 20], correct: [0, 20], agent: [17, 20] },
        view: { position: [0.44, 0.93, 1.62], target: [-0.13, -0.15, 1.03] },
        clock: [[87, 2.4], [87, 2.4], [324, 10.5], [600, 1.6], [600, 5]],
        moved: [{ body: "wooden_cabinet", was: "the drawers were here", is: "now they are here" }],
        seen: { until: 285, says: "measured position of the handle" },
        say: {
          policy: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, "The hand waits where the drawer used to be."], [599, "After 600 steps, it is still there."]],
          correct: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, (n) => `After ${n} corrections, the hand is near the old place.`], [299, (n) => `After ${n} corrections, it is still at the old place.`]],
          agent: [[0, "π0.5 reaches for the drawer."], [72, "Small corrections begin."], [87, "The agent measures where the handle is now."], [130, "It moves the hand there."], [196, "It pulls, but the handle slips out."], [221, "It looks again and tries a flatter angle."], [265, "This time the gripper holds the handle."], [324, "The task is done at the second attempt."]],
        },
      },
    ],
  },
  t9: {
    asked: "Put the wine bottle on the rack.",
    line: "fails in both scenes below.",
    rows: [
      {
        about: "The hand comes down <b>4&nbsp;cm</b> too low, knocks the bottle over and closes without it.",
        rescued: { policy: [0, 144], correct: [87, 144] },
        view: { position: [0.42, 0.66, 1.5], target: [-0.19, -0.13, 1.07] },
        clock: [[64, 2.2], [64, 1.5], [127, 5], [300, 3.2], [300, 1.8]],
        astray: 24,
        say: {
          policy: [[0, "π0.5 moves down to the bottle."], [64, "The hand moves too low."], [72, "It knocks the bottle over."], [84, "The gripper closes without the bottle."], [96, "It continues to try."], [250, "It finally lifts the bottle."], [276, "Then it drops the bottle."]],
          correct: [[0, "π0.5 moves down to the bottle."], [64, `${fixed}4 cm.`], [69, "Then π0.5 goes on by itself."], [78, "It grasps the neck and lifts the bottle."], [102, "It carries the bottle to the rack."], [126, done(1)]],
        },
      },
      {
        title: "The bottle and the rack have been moved",
        about: "They have swapped places with the bowl and the cabinet. The hand knocks the bottle over.",
        rescued: { policy: [0, 20], correct: [0, 20], agent: [12, 20] },
        view: { position: [0.62, 0.86, 1.68], target: [-0.1, -0.14, 1.12] },
        clock: [[82, 2.4], [82, 2.4], [416, 14], [600, 1.4], [600, 5]],
        moved: [{ body: "wine_rack", was: "the rack was here", is: "now the rack is here" }, { body: "wine_bottle", was: "the bottle was here" }],
        seen: { until: 260, says: "measured position of the bottle" },
        say: {
          policy: [[0, "π0.5 reaches for the bottle."], [56, "Small corrections begin."], [76, "The bottle falls over."], [92, "The gripper closes without the bottle."], [108, "It moves to the rack without the bottle."], [599, "After 600 steps, the bottle still lies there."]],
          correct: [[0, "π0.5 reaches for the bottle."], [56, "Small corrections begin."], [76, "The bottle falls over."], [92, "The gripper closes without the bottle."], [108, (n) => `After ${n} corrections, the gripper is empty.`], [299, (n) => `After ${n} corrections, the bottle still lies there.`]],
          agent: [[0, "π0.5 reaches for the bottle."], [56, "Small corrections begin."], [76, "The bottle falls over."], [82, "The agent looks and moves above the table."], [131, "It measures the bottle lying on the table."], [146, "It closes too high and misses the bottle."], [167, "It tries to grasp the neck and gets stuck."], [211, "It looks again from above."], [238, "It moves the hand further down than before."], [262, "This time the gripper holds the bottle."], [312, "It carries the bottle to the rack."], [365, "It puts the bottle down and lets go."], [415, "The task is done at the third attempt."]],
        },
      },
    ],
  },
  t5: {
    asked: "Push the plate to the front of the stove.",
    line: "fails in both scenes below.",
    rows: [
      {
        about: "The hand stops <b>9&nbsp;cm</b> above the table and later moves on without the plate.",
        rescued: { policy: [0, 119], correct: [51, 119] },
        view: { position: [0.6, 0.4, 1.66], target: [-0.06, 0.05, 0.98] },
        clock: [[60, 2.1], [60, 1.5], [189, 7.5], [300, 3], [300, 1.8]],
        astray: 60,
        say: {
          policy: [[0, "π0.5 reaches for the plate."], [48, "The hand waits above it."], [132, "It moves down onto the plate."], [146, "It moves on without the plate."], [272, "It pushes without the plate."], [299, "After 300 steps, the plate is where it was."]],
          correct: [[0, "π0.5 reaches for the plate."], [48, "The hand waits above it."], [60, `${fixed}4 cm.`], [65, "Then π0.5 goes on by itself."], [78, "It moves down at the edge of the plate."], [90, "It pushes the plate to the stove."], [188, done(1)]],
        },
      },
      {
        title: "The plate has been moved",
        about: "It has swapped places with the wine bottle. The hand starts above the plate but moves to its old place, <b>27&nbsp;cm</b> away.",
        rescued: { policy: [0, 20], correct: [0, 20], agent: [11, 20] },
        view: { position: [0.4, 0.34, 1.96], target: [-0.12, 0.03, 0.97] },
        clock: [[62, 2], [62, 2.4], [156, 6], [300, 4], [600, 2.5], [600, 5]],
        moved: [{ body: "plate", was: "the plate was here", is: "now it is here" }],
        seen: { until: 118, says: "measured position of the plate" },
        say: {
          policy: [[0, "The hand starts above the plate."], [30, "Small corrections begin."], [42, "It moves to where the plate used to be."], [62, "It stays near the old place."], [158, "It grasps the bottle and pushes it instead."], [210, "It lets go and tries again."], [599, "After 600 steps, the plate has not moved."]],
          correct: [[0, "The hand starts above the plate."], [30, "Small corrections begin."], [42, "It moves to where the plate used to be."], [62, (n) => `After ${n} corrections, the hand is far from the plate.`], [299, (n) => `After ${n} corrections, the plate has not moved.`]],
          agent: [[0, "The hand starts above the plate."], [30, "Small corrections begin."], [42, "It moves to where the plate used to be."], [62, "The agent measures the plate and moves there."], [90, "It moves down and grasps the rim."], [118, "It lifts the plate."], [135, "It carries the plate to the stove."], [156, "The task is done at the first attempt."]],
        },
      },
    ],
  },
  t3: {
    asked: "Open the top drawer and put the bowl inside.",
    line: "skips the first part.",
    rows: [
      {
        about: "The hand takes the bowl first and puts it on top of the closed cabinet.",
        rescued: { policy: [0, 160], correct: [32, 160] },
        view: { position: [0.62, 0.78, 1.6], target: [-0.03, -0.09, 1.06] },
        clock: [[16, 1], [16, 1.6], [200, 10], [300, 1.6], [300, 1.8]],
        astray: 40,
        say: {
          policy: [[0, "π0.5 starts."], [16, "It moves to the bowl while the drawer is closed."], [56, "It lifts the bowl."], [104, "It puts the bowl on top of the cabinet."], [136, "The drawer has not been opened."]],
          correct: [[0, "π0.5 starts."], [16, `${fixed}9 cm.`], [21, "Now π0.5 moves to the drawer first."], [52, "It opens the top drawer."], [82, "It moves back to the bowl."], [134, "It carries the bowl to the drawer."], [199, done(1)]],
        },
      },
      {
        title: "The bowl has been moved",
        about: "It has swapped places with the cream cheese, <b>14&nbsp;cm</b> away. π0.5 still finds it in <b>20 of 20</b> episodes, so no help is needed.",
      },
    ],
  },
};
