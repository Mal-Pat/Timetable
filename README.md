# Timetable Generator

Given student preferences and faculty slot preferences, along with number of slots, this program finds the optimal timetable based on how much you want to trade-off between student preferences and faculty slot preferences.

`ReadData` takes in the output directory name and input directory containing the data. It cleans the input data and arranges it in the output directory.

`BalancedGroupCourses` takes in a `ReadData` object, the output directory name that will contain the grouped courses, and a list of length 3 containing the weights assigned to the student penalty, the faculty penalty, and the penalty for variance in number of courses across slots respectively. It finds the optimal grouping of courses, writes the penalties into a file and generates the heatmap associated with it.

`Changes` takes in a `BalancedGroupCourses` object and the directory containing the requested changes. It performs the changes, writes the new penalties into a file and generates the heatmap associated with it.