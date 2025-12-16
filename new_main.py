import pandas as pd
import numpy as np
import os
import networkx as nx
import json
import seaborn as sns
import matplotlib.pyplot as plt

class ReadData:

    def __init__(self, dir_name, data_dir):
        self.dir = f'{dir_name}'

        self.data_dir = f'{data_dir}'
        self.spref_dir = f'{data_dir}/stud_pref'
        self.file_slot_pref_in_dir = f'{data_dir}/slot_pref.csv'

        self.to_drop_dir = f'{data_dir}/to_drop'
        self.file_aliases = f'{data_dir}/aliases.csv'

        self.file_og_spref_data = self.dir + '/og_spref_data.csv'
        self.file_spref_data = self.dir + '/spref_data.csv'

        self.file_weights = self.dir + '/weights.csv'
        self.file_slot_prefs = self.dir + '/slot_pref.csv'

        if not os.path.exists(self.dir):
            os.makedirs(self.dir)



    def read_spref_csv(self):
        run = 0

        # We sort the files in the spref_dir to make it deterministic across all systems, as order affects grouping.
        for file in sorted(os.listdir(self.spref_dir)):
            if file.endswith(".csv"):
                fname = os.path.join(self.spref_dir, file)

                # For the first run, just read the data. After the first run, start merging the data.
                if run == 0:
                    og_spref_data = pd.read_csv(fname, delimiter='\t')
                    run += 1
                else:
                    og_spref_data = og_spref_data.merge(pd.read_csv(fname, delimiter='\t'), how='outer')

        # Drop the row of course credits
        og_spref_data.drop(0, axis=0, inplace=True)

        # Drop the column of total credits CD
        og_spref_data.drop('CD', axis=1, inplace=True)

        # Substitute the 'Y' with 1 and empty cells with 0
        for column in og_spref_data.columns[2:]:
            og_spref_data[column] = og_spref_data[column].map({'Y' : 1, ' ' : 0, np.nan : 0})

        og_spref_data.to_csv(self.file_og_spref_data, index=False)



    def clean_spref_data(self):
        # Read og_spref_data
        spref_data = pd.read_csv(self.file_og_spref_data)

        # Drop the courses in to_drop_dir
        if os.path.exists(self.to_drop_dir):
          for file in os.listdir(self.to_drop_dir):
              if file.endswith(".csv"):
                  fname = os.path.join(self.to_drop_dir, file)
                  for course in pd.read_csv(fname):
                      spref_data.drop(course, axis=1, inplace=True)

        # Merge the courses with different aliases under a common name
        if os.path.exists(self.file_aliases):
          aliases = pd.read_csv(self.file_aliases)
          for i in range(len(aliases)):
              # Var course_name is the name under which all aliases will be merged
              course_name = aliases['course1'][i]
              # If course_name is not present in spref_data, create a column of zeros for it
              if course_name not in spref_data:
                  spref_data[course_name] = 0
              # Add the data from all other alias courses into course_name column
              for col in list(aliases.columns)[1:]:
                  spref_data[course_name] += spref_data[aliases[col][i]]
                  spref_data.drop(aliases[col][i], axis=1, inplace=True)

        spref_data.to_csv(self.file_spref_data, index=False)



    def generate_weights(self):
        spref_data = pd.read_csv(self.file_spref_data)

        # Drop the roll numbers and names
        spref_data = spref_data.iloc[:,2:]

        courses = list(spref_data.columns)
        weights = pd.DataFrame()

        for i in range(len(courses) - 1):
            course = courses.pop(0)
            for j in range(len(courses)):
                weights = weights._append({'course1' : course, 'course2' : courses[j], 'weight' : spref_data.loc[spref_data[course]==1,courses[j]].sum()}, ignore_index=True)

        weights.to_csv(self.file_weights, index=False)



    def read_slot_pref(self):
        if os.path.exists(self.file_slot_pref_in_dir):
            slot_prefs = pd.read_csv(self.file_slot_pref_in_dir)

            for course in slot_prefs['course']:
                # Check if all columns except course are null at any row
                if slot_prefs.loc[slot_prefs['course'] == course].iloc[:,1:].isnull().all().all():
                    # Drop such a row
                    slot_prefs = slot_prefs[~(slot_prefs['course'] == course)]

            slot_prefs.to_csv(self.file_slot_prefs, index=False)



    def do_all(self):
        self.read_spref_csv()
        self.clean_spref_data()
        self.generate_weights()
        self.read_slot_pref()





class GroupCourses:

    default_grp = 'z'
    group_names = list('abcdefghijklmnopqrstuvwxy')
    slot_names = list('ABCDEFGHIJKLMNOPQRSTUVWXY')

    def __init__(self, w_obj, g_dir_name, n_slots):
        self.dir = w_obj.dir
        self.file_weights = w_obj.file_weights
        self.file_spref_data = w_obj.file_spref_data

        self.g_dir = f'{self.dir}/{g_dir_name}'

        if not os.path.exists(self.g_dir):
            os.makedirs(self.g_dir)

        self.share_dir = self.g_dir + '/share'

        if not os.path.exists(self.share_dir):
            os.makedirs(self.share_dir)

        self.file_grouping = self.g_dir + '/grouping.csv'
        self.file_grouping_matrix = self.g_dir + '/grouping_matrix.jsonl'

        self.file_groups_list = self.share_dir + '/groups_list.csv'
        self.file_heatmap = self.share_dir + '/heatmap.png'
        self.file_common_students = self.share_dir + '/common_students.csv'

        self.n_slots = n_slots
        self.grps = GroupCourses.group_names[:n_slots]
        self.slots = GroupCourses.slot_names[:n_slots]



    def create_graph(self):
        weights = pd.read_csv(self.file_weights)

        graph = nx.Graph()
        for i in range(len(weights)):
            graph.add_edge(weights.iloc[i,0], weights.iloc[i,1], weight = weights.iloc[i,2])

        # Assign default group to each
        for node in graph.nodes():
            graph.nodes[node]['group'] = GroupCourses.default_grp

        self.num_nodes = len(graph.nodes())

        return graph



    # Remove all edges whose endpoint nodes have differet groups
    def eliminate_edges_with_different_group_nodes(graph, edge):
        score = 0

        for node in graph.nodes():
            if graph.nodes[node]['group'] != GroupCourses.default_grp:
                
                # Remove edges of different group nodes attached to first [0] node of edge
                if graph.nodes[node]['group'] != graph.nodes[edge[0]]['group'] and graph.has_edge(edge[0], node):
                    score += graph[edge[0]][node]['weight']
                    graph.remove_edge(edge[0], node)
                
                # Remove edges of different group nodes attached to second [1] node of edge
                if graph.nodes[node]['group'] != graph.nodes[edge[1]]['group'] and graph.has_edge(edge[1], node):
                    score += graph[edge[1]][node]['weight']
                    graph.remove_edge(edge[1], node)
        
        return graph, score



    # Assign grps to the nodes of max weight edge such that score is maximized
    def assign_groups_to_max_edge_nodes(self, graph):
        # Finding edge with maximum weight such that both nodes don't already have the same group assigned to both, which would put this in an infinite loop
        max_edge = max(graph.edges(data=True), key = lambda x : x[2].get('weight', 0) if ((graph.nodes[x[0]]['group']!=graph.nodes[x[1]]['group']) or (graph.nodes[x[0]]['group']==GroupCourses.default_grp or graph.nodes[x[1]]['group']==GroupCourses.default_grp)) else -1)

        info_dict = {'score' : -1, 'graph' : graph, 'slot0' : -1, 'slot1' : -1, 'slot_sum' : -1}

        # Case where both nodes of max_edge have no group assigned to them.
        if graph.nodes[max_edge[0]]['group'] == GroupCourses.default_grp and graph.nodes[max_edge[1]]['group'] == GroupCourses.default_grp:
            # Taking all possible (slot0,slot1) pairs
            for s0 in range(self.n_slots):
                for s1 in range(self.n_slots):
                    # Creating test_graph and assigning grps to the max_edge nodes
                    test_graph = graph.copy()
                    test_graph.nodes[max_edge[0]]['group'] = self.grps[s0]
                    test_graph.nodes[max_edge[1]]['group'] = self.grps[s1]

                    test_graph, score = GroupCourses.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                    slot_sum = self.slot_sizes[s0] + self.slot_sizes[s1]

                    if score > info_dict['score'] or (score == info_dict['score'] and slot_sum < info_dict['slot_sum']):
                        info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot0' : s0, 'slot1' : s1, 'slot_sum' : slot_sum})

                    # After this point, other group pairs will not contribute to any increase in score, so we can break
                    if self.slot_sizes[s0]==0 and self.slot_sizes[s1]==0:
                        break

        # Case where only the first [0] node of max_edge has no group assigned to it.
        elif graph.nodes[max_edge[0]]['group']==GroupCourses.default_grp and graph.nodes[max_edge[1]]['group']!=GroupCourses.default_grp:
            for s0 in range(self.n_slots):
                # Creating test_graph and assigning grps to the first [0] max_edge node
                test_graph = graph.copy()
                test_graph.nodes[max_edge[0]]['group'] = self.grps[s0]

                test_graph, score = GroupCourses.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                slot_sum = self.slot_sizes[s0]

                if score > info_dict['score'] or (score == info_dict['score'] and slot_sum < info_dict['slot_sum']):
                    info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot0' : s0, 'slot_sum' : slot_sum})

                # After this point, other group pairs will not contribute to any increase in score, so we can break
                if self.slot_sizes[s0]==0:
                    break

        # Case where only the second node of max_edge has no group assigned to it.
        elif graph.nodes[max_edge[1]]['group']==GroupCourses.default_grp and graph.nodes[max_edge[0]]['group']!=GroupCourses.default_grp:
            for s1 in range(self.n_slots):
                # Creating test_graph and assigning grps to the second [1] max_edge node
                test_graph = graph.copy()
                test_graph.nodes[max_edge[1]]['group'] = self.grps[s1]

                test_graph, score = GroupCourses.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                slot_sum = self.slot_sizes[s1]

                if score > info_dict['score'] or (score == info_dict['score'] and slot_sum < info_dict['slot_sum']):
                    info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot1' : s1, 'slot_sum' : slot_sum})

                # After this point, other group pairs will not contribute to any increase in score, so we can break
                if self.slot_sizes[s1]==0:
                    break

        else:   # Case where both nodes of max_edge have grps assigned to them.
            pass

        return info_dict



    def generate_grouping(self):
        self.slot_sizes = [0]*self.n_slots
        
        graph = self.create_graph()

        while(True):
            print(self.slot_sizes)
            info_dict = self.assign_groups_to_max_edge_nodes(graph)
            graph = info_dict['graph']
            s0, s1 = info_dict['slot0'], info_dict['slot1']
            if s0 >= 0:
                self.slot_sizes[s0] = self.slot_sizes[s0] + 1
            if s1 >= 0:
                self.slot_sizes[s1] = self.slot_sizes[s1] + 1
            if sum(self.slot_sizes) == self.num_nodes:
                break

        # Converting self.grouped_graph into a dataframe
        grouping = pd.DataFrame([('group','course')]+[(node_data[1]['group'], node_data[0]) for node_data in graph.nodes(data=True)])

        # Publishing the grouping to a csv file
        grouping.to_csv(self.file_grouping, index=False, header=False)



    # Calculate s-penalty associated with the grouping
    def s_penalty(self):
        weights = pd.read_csv(self.file_weights)
        grouping = pd.read_csv(self.file_grouping)

        cost = 0

        for i in range(len(grouping)-1):
            for j in range(i+1, len(grouping)):
                if grouping['group'][i] == grouping['group'][j]:
                    c1 = grouping['course'][i]
                    c2 = grouping['course'][j]
                    cost += weights[((weights.course1==c1) & (weights.course2==c2)) | ((weights.course1==c2) & (weights.course2==c1))].iloc[0,2]

        return cost



    def create_grouping_matrix(self):
        weights = pd.read_csv(self.file_weights)
        grouping = pd.read_csv(self.file_grouping)

        with open(self.file_grouping_matrix, 'w', encoding='utf-8') as outfile:  
            for grp in self.grps:
                df_group = grouping.loc[grouping['group']==grp, 'course']
                l = len(df_group)
                matrix = np.zeros((l,l))

                for i in range(l - 1):
                    for j in range(i + 1, l):
                        matrix[i][j] = weights[((weights.course1 == df_group.iloc[i]) & (weights.course2 == df_group.iloc[j])) | ((weights.course1 == df_group.iloc[i]) & (weights.course2 == df_group.iloc[j]))].iloc[0,2]
                        matrix[j][i] = matrix[i][j]

                json.dump({grp: matrix.tolist()}, outfile)
                outfile.write('\n')



    def heatmap(self):
        fig, axs = plt.subplots(ncols = 4, nrows = 3)
        
        if not os.path.exists(self.file_grouping_matrix):
            self.create_grouping_matrix()

        fig.suptitle('s-penalty = ' + str(self.s_penalty()))

        with open(self.file_grouping_matrix, 'r', encoding='utf-8') as infile:
            i,j = 0,0
            for line in infile:
                line_obj = json.loads(line)
                group = list(line_obj.keys())[0]
                matrix = line_obj[group]
                sns.heatmap(matrix, cmap="Reds", annot=True, cbar=False, ax=axs[j][i], vmin=0, vmax=5)
                if i==3:
                    i = 0
                    j += 1
                else:
                    i += 1

        fig.colorbar(axs[0][0].collections[0], cax=axs[2][3])

        plt.savefig(self.file_heatmap)


    
    def create_groups_list(self):
        grouping = pd.read_csv(self.file_grouping)

        groups_list = pd.DataFrame()

        for grp in self.grps:
            df_group = grouping.loc[grouping['group']==grp, 'course']
            for i in range(len(df_group)):
                groups_list = groups_list._append({'group' : grp, 'course' : df_group.iloc[i]}, ignore_index=True)
            groups_list = groups_list._append({'group': np.nan, 'course': np.nan}, ignore_index=True)

        groups_list.to_csv(self.file_groups_list, index=False)

    

    def create_common_students(self):
        weights = pd.read_csv(self.file_weights)
        spref_data = pd.read_csv(self.file_spref_data)
        grouping = pd.read_csv(self.file_grouping)

        common_students = pd.DataFrame({'group': [], 'course1': [], 'course2': [], 'roll_or_num': [], 'name': []})

        # Run over every group
        for grp in self.grps:
            # Select all the courses in group grp
            df_group = grouping.loc[grouping['group']==grp, 'course']
            l = len(df_group)

            # Run over all unique pairs of courses in a group
            for i in range(l - 1):
                for j in range(i + 1, l):
                    c1, c2 = df_group.iloc[i], df_group.iloc[j]
                    weight = weights[((weights.course1 == c1) & (weights.course2 == c2)) | ((weights.course1 == c1) & (weights.course2 == c2))].iloc[0,2]
                    # Check if the weight of the pair of courses is non-zero
                    if 0 != weight:
                        # Add the pair of courses to the csv file
                        common_students = common_students._append({'group': grp, 'course1': c1, 'course2': c2, 'roll_or_num': weight}, ignore_index=True)
                        # Select all students who are common between the two courses
                        roll_and_name_data = spref_data[(spref_data[c1]==1) & (spref_data[c2]==1)].iloc[:,:2]
                        # Add the roll and name for each common student to the csv
                        for k in range(len(roll_and_name_data)):
                            common_students = common_students._append({'roll_or_num': roll_and_name_data.iloc[k,0], 'name': roll_and_name_data.iloc[k,1]}, ignore_index=True)  

        common_students.to_csv(self.file_common_students, index=False)



    def do_all(self):
        self.generate_grouping()
        print(self.s_penalty())
        self.heatmap()
        self.create_groups_list()
        self.create_common_students()





class Changes:

    default_grp = 'z'
    group_names = list('abcdefghijklmnopqrstuvwxy')
    slot_names = list('ABCDEFGHIJKLMNOPQRSTUVWXY')



    def __init__(self, g_obj, c_dir_name):
        self.dir = g_obj.dir
        self.file_weights = g_obj.file_weights
        self.file_spref_data = g_obj.file_spref_data

        self.g_dir = g_obj.g_dir
        self.file_grouping = g_obj.file_grouping

        self.c_dir = f'{self.g_dir}/{c_dir_name}'

        if not os.path.exists(self.c_dir):
            os.makedirs(self.c_dir)

        self.file_changes = self.c_dir + '/changes.csv'

        if not os.path.exists(self.file_changes):
            pd.DataFrame({'course':[],'group':[]}).to_csv(self.file_changes, index=False)
        
        self.file_c_grouping = self.c_dir + '/c_grouping.csv'
        self.file_c_grouping_matrix = self.c_dir + '/c_grouping_matrix.jsonl'
        self.file_c_heatmap = self.c_dir + '/c_heatmap.png'
        self.file_c_groups_list = self.c_dir + '/c_groups_list.csv'
        self.file_c_common_students = self.c_dir + '/c_common_students.csv'

        self.n_slots = g_obj.n_slots
        self.grps = g_obj.grps
        if hasattr(g_obj, 'slots'): self.slots = g_obj.slots



    def read_changes(self):
        changes = pd.read_csv(self.file_changes)
        c_grouping = pd.read_csv(self.file_grouping)

        for i in range(len(changes)):
            c_grouping.loc[c_grouping['course']==changes['course'][i], 'group'] = changes['group'][i]

        c_grouping.to_csv(self.file_c_grouping, index=False)

    

    # Calculate s-penalty associated with the changed grouping
    def s_penalty(self):
        weights = pd.read_csv(self.file_weights)
        c_grouping = pd.read_csv(self.file_c_grouping)

        cost = 0

        for i in range(len(c_grouping)-1):
            for j in range(i+1, len(c_grouping)):
                if c_grouping['group'][i] == c_grouping['group'][j]:
                    c1 = c_grouping['course'][i]
                    c2 = c_grouping['course'][j]
                    cost += weights[((weights.course1==c1) & (weights.course2==c2)) | ((weights.course1==c2) & (weights.course2==c1))].iloc[0,2]

        return cost


    
    def create_grouping_matrix(self):
        weights = pd.read_csv(self.file_weights)
        c_grouping = pd.read_csv(self.file_c_grouping)

        with open(self.file_c_grouping_matrix, 'w', encoding='utf-8') as outfile:  
            for grp in self.grps:
                df_group = c_grouping.loc[c_grouping['group']==grp, 'course']
                l = len(df_group)
                matrix = np.zeros((l,l))

                for i in range(l - 1):
                    for j in range(i + 1, l):
                        matrix[i][j] = weights[((weights.course1 == df_group.iloc[i]) & (weights.course2 == df_group.iloc[j])) | ((weights.course1 == df_group.iloc[i]) & (weights.course2 == df_group.iloc[j]))].iloc[0,2]
                        matrix[j][i] = matrix[i][j]

                json.dump({grp: matrix.tolist()}, outfile)
                outfile.write('\n')
    


    def heatmap(self):
        fig, axs = plt.subplots(ncols = 4, nrows = 3)
        
        if not os.path.exists(self.file_c_grouping_matrix):
            self.create_grouping_matrix()

        fig.suptitle('s-penalty = ' + str(self.s_penalty()))

        with open(self.file_c_grouping_matrix, 'r', encoding='utf-8') as infile:
            i,j = 0,0
            for line in infile:
                line_obj = json.loads(line)
                group = list(line_obj.keys())[0]
                matrix = line_obj[group]
                sns.heatmap(matrix, cmap="Reds", annot=True, cbar=False, ax=axs[j][i], vmin=0, vmax=5)
                if i==3:
                    i = 0
                    j += 1
                else:
                    i += 1

        fig.colorbar(axs[0][0].collections[0], cax=axs[2][3])
        plt.savefig(self.file_c_heatmap)
    


    def create_groups_list(self):
        c_grouping = pd.read_csv(self.file_c_grouping)

        c_groups_list = pd.DataFrame()

        for grp in self.grps:
            df_group = c_grouping.loc[c_grouping['group']==grp, 'course']
            for i in range(len(df_group)):
                c_groups_list = c_groups_list._append({'group' : grp, 'course' : df_group.iloc[i]}, ignore_index=True)
            c_groups_list = c_groups_list._append({'group': np.nan, 'course': np.nan}, ignore_index=True)

        c_groups_list.to_csv(self.file_c_groups_list, index=False)

    

    def create_common_students(self):
        weights = pd.read_csv(self.file_weights)
        spref_data = pd.read_csv(self.file_spref_data)
        c_grouping = pd.read_csv(self.file_c_grouping)

        c_common_students = pd.DataFrame({'group': [], 'course1': [], 'course2': [], 'roll_or_num': [], 'name': []})

        # Run over every group
        for grp in self.grps:
            # Select all the courses in group grp
            df_group = c_grouping.loc[c_grouping['group']==grp, 'course']
            l = len(df_group)

            # Run over all unique pairs of courses in a group
            for i in range(l - 1):
                for j in range(i + 1, l):
                    c1, c2 = df_group.iloc[i], df_group.iloc[j]
                    weight = weights[((weights.course1 == c1) & (weights.course2 == c2)) | ((weights.course1 == c1) & (weights.course2 == c2))].iloc[0,2]
                    # Check if the weight of the pair of courses is non-zero
                    if 0 != weight:
                        # Add the pair of courses to the csv file
                        c_common_students = c_common_students._append({'group': grp, 'course1': c1, 'course2': c2, 'roll_or_num': weight}, ignore_index=True)
                        # Select all students who are common between the two courses
                        roll_and_name_data = spref_data[(spref_data[c1]==1) & (spref_data[c2]==1)].iloc[:,:2]
                        # Add the roll and name for each common student to the csv
                        for k in range(len(roll_and_name_data)):
                            c_common_students = c_common_students._append({'roll_or_num': roll_and_name_data.iloc[k,0], 'name': roll_and_name_data.iloc[k,1]}, ignore_index=True)  

        c_common_students.to_csv(self.file_c_common_students, index=False)


    
    def do_all(self):
        self.read_changes()
        print(self.s_penalty())
        self.heatmap()
        self.create_groups_list()





class BalancedGroupCourses:

    default_grp = 'Z'
    group_names = list('ABCDEFGHIJKLMNOPQRSTUVWXY')

    def __init__(self, w_obj, g_dir_name, n_slots, para):
        self.dir = w_obj.dir
        self.file_weights = w_obj.file_weights
        self.file_spref_data = w_obj.file_spref_data
        self.file_slot_prefs = w_obj.file_slot_prefs

        self.g_dir = f'{self.dir}/{g_dir_name}'

        if not os.path.exists(self.g_dir):
            os.makedirs(self.g_dir)

        self.share_dir = self.g_dir + '/share'

        if not os.path.exists(self.share_dir):
            os.makedirs(self.share_dir)

        self.file_grouping = self.g_dir + '/grouping.csv'
        self.file_grouping_matrix = self.g_dir + '/grouping_matrix.jsonl'

        self.file_groups_list = self.share_dir + '/groups_list.csv'
        self.file_heatmap = self.share_dir + '/heatmap.png'
        self.file_common_students = self.share_dir + '/common_students.csv'
        self.file_info = self.share_dir + '/info.txt'

        self.n_slots = n_slots
        self.grps = BalancedGroupCourses.group_names[:n_slots]

        self.fpenalty = {'p1': 0, 'p2': 1, 'p3': 2, 'p4': 3, 'p5': 4, 'e1': 10, 'e2': 10}
        self.fpenalty_none = 7
        self.para = para



    def create_graph(self):
        weights = pd.read_csv(self.file_weights)

        graph = nx.Graph()
        for i in range(len(weights)):
            graph.add_edge(weights.iloc[i,0], weights.iloc[i,1], weight = weights.iloc[i,2])

        # Assign default group to each
        for node in graph.nodes():
            graph.nodes[node]['group'] = BalancedGroupCourses.default_grp

        self.num_nodes = len(graph.nodes())

        return graph



    # Remove all edges whose endpoint nodes have differet groups
    def eliminate_edges_with_different_group_nodes(graph, edge):
        score = 0

        for node in graph.nodes():
            if graph.nodes[node]['group'] != BalancedGroupCourses.default_grp:
                
                # Remove edges of different group nodes attached to first [0] node of edge
                if graph.nodes[node]['group'] != graph.nodes[edge[0]]['group'] and graph.has_edge(edge[0], node):
                    score += graph[edge[0]][node]['weight']
                    graph.remove_edge(edge[0], node)
                
                # Remove edges of different group nodes attached to second [1] node of edge
                if graph.nodes[node]['group'] != graph.nodes[edge[1]]['group'] and graph.has_edge(edge[1], node):
                    score += graph[edge[1]][node]['weight']
                    graph.remove_edge(edge[1], node)
        
        return graph, score



    # Assign grps to the nodes of max weight edge such that score is maximized
    def assign_groups_to_max_edge_nodes(self, graph, slot_prefs):
        # Finding edge with maximum weight such that both nodes don't already have the same group assigned to both, which would put this in an infinite loop
        max_edge = max(graph.edges(data=True), key = lambda x : x[2].get('weight', 0) if ((graph.nodes[x[0]]['group']!=graph.nodes[x[1]]['group']) or (graph.nodes[x[0]]['group']==BalancedGroupCourses.default_grp or graph.nodes[x[1]]['group']==BalancedGroupCourses.default_grp)) else -1)

        # Check the slot_prefs for both the courses at the nodes of max_edge
        slot_pref = {}
        for i in [0,1]:
            course_slot_pref = {}
            if slot_prefs['course'].isin([max_edge[i]]).any():
                # Go over all pref and excl
                for col in list(slot_prefs.columns)[1:]:
                    # Check that the pref isn't empty
                    if not pd.isnull(slot_prefs.loc[(slot_prefs['course'] == max_edge[i]), col].iloc[0]):
                        course_slot_pref[col] = slot_prefs.loc[(slot_prefs['course'] == max_edge[i]), col].iloc[0]
            slot_pref[max_edge[i]] = course_slot_pref

        info_dict = {'score' : -1, 'graph' : graph, 'slot0' : -1, 'slot1' : -1, 'slot_sum' : 1000, 'f_score': 1000}

        # Case where both nodes of max_edge have no group assigned to them.
        if graph.nodes[max_edge[0]]['group'] == BalancedGroupCourses.default_grp and graph.nodes[max_edge[1]]['group'] == BalancedGroupCourses.default_grp:
            # Taking all possible (slot0,slot1) pairs
            for s0 in range(self.n_slots):
                for s1 in range(self.n_slots):
                    # Creating test_graph and assigning grps to the max_edge nodes
                    test_graph = graph.copy()
                    test_graph.nodes[max_edge[0]]['group'] = self.grps[s0]
                    test_graph.nodes[max_edge[1]]['group'] = self.grps[s1]

                    test_graph, score = BalancedGroupCourses.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                    slot_sum = self.slot_sizes[s0] + self.slot_sizes[s1]

                    slots_assigned = [s0,s1]
                    f_score = 0
                    for i in [0,1]:
                        tracker = 0
                        for key in slot_pref[max_edge[i]].keys():
                            if slot_pref[max_edge[i]][key] == self.grps[slots_assigned[i]]:
                                f_score += self.fpenalty[key]
                                tracker += 1
                                break
                        if tracker == 0:
                            f_score += self.fpenalty_none


                    if (self.para[0]*score + self.para[1]*info_dict['f_score'] + self.para[2]*info_dict['slot_sum'] >= self.para[0]*info_dict['score'] + self.para[1]*f_score + self.para[2]*slot_sum):
                        info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot0' : s0, 'slot1' : s1, 'slot_sum' : slot_sum, 'f_score': f_score})

        # Case where only the first [0] node of max_edge has no group assigned to it.
        elif graph.nodes[max_edge[0]]['group']==BalancedGroupCourses.default_grp and graph.nodes[max_edge[1]]['group']!=BalancedGroupCourses.default_grp:
            for s0 in range(self.n_slots):
                # Creating test_graph and assigning grps to the first [0] max_edge node
                test_graph = graph.copy()
                test_graph.nodes[max_edge[0]]['group'] = self.grps[s0]

                test_graph, score = BalancedGroupCourses.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                slot_sum = self.slot_sizes[s0]

                f_score = 0
                tracker = 0
                for key in slot_pref[max_edge[0]].keys():
                    if slot_pref[max_edge[0]][key] == self.grps[s0]:
                        f_score += self.fpenalty[key]
                        tracker += 1
                        break
                if tracker == 0:
                    f_score += self.fpenalty_none

                if (self.para[0]*score + self.para[1]*info_dict['f_score'] + self.para[2]*info_dict['slot_sum'] >= self.para[0]*info_dict['score'] + self.para[1]*f_score + self.para[2]*slot_sum):
                    info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot0' : s0, 'slot_sum' : slot_sum, 'f_score': f_score})

        # Case where only the second node of max_edge has no group assigned to it.
        elif graph.nodes[max_edge[1]]['group']==BalancedGroupCourses.default_grp and graph.nodes[max_edge[0]]['group']!=BalancedGroupCourses.default_grp:
            for s1 in range(self.n_slots):
                # Creating test_graph and assigning grps to the second [1] max_edge node
                test_graph = graph.copy()
                test_graph.nodes[max_edge[1]]['group'] = self.grps[s1]

                test_graph, score = BalancedGroupCourses.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                slot_sum = self.slot_sizes[s1]

                f_score = 0
                tracker = 0
                for key in slot_pref[max_edge[1]].keys():
                    if slot_pref[max_edge[1]][key] == self.grps[s1]:
                        f_score += self.fpenalty[key]
                        tracker += 1
                        break
                if tracker == 0:
                    f_score += self.fpenalty_none

                if (self.para[0]*score + self.para[1]*info_dict['f_score'] + self.para[2]*info_dict['slot_sum'] >= self.para[0]*info_dict['score'] + self.para[1]*f_score + self.para[2]*slot_sum):
                    info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot1' : s1, 'slot_sum' : slot_sum, 'f_score': f_score})

        else:   # Case where both nodes of max_edge have grps assigned to them.
            pass

        return info_dict



    def generate_grouping(self):
        self.slot_sizes = [0]*self.n_slots

        slot_prefs = pd.read_csv(self.file_slot_prefs)
        
        graph = self.create_graph()

        while(True):
            info_dict = self.assign_groups_to_max_edge_nodes(graph, slot_prefs)
            graph = info_dict['graph']
            s0, s1 = info_dict['slot0'], info_dict['slot1']
            if s0 >= 0:
                self.slot_sizes[s0] = self.slot_sizes[s0] + 1
            if s1 >= 0:
                self.slot_sizes[s1] = self.slot_sizes[s1] + 1
            print(self.slot_sizes)
            if sum(self.slot_sizes) == self.num_nodes:
                break

        # Converting self.grouped_graph into a dataframe
        grouping = pd.DataFrame([('group','course')]+[(node_data[1]['group'], node_data[0]) for node_data in graph.nodes(data=True)])

        # Publishing the grouping to a csv file
        grouping.to_csv(self.file_grouping, index=False, header=False)



    # Calculate s-penalty associated with the grouping
    def s_penalty(self):
        weights = pd.read_csv(self.file_weights)
        grouping = pd.read_csv(self.file_grouping)

        cost = 0

        for i in range(len(grouping)-1):
            for j in range(i+1, len(grouping)):
                if grouping['group'][i] == grouping['group'][j]:
                    c1 = grouping['course'][i]
                    c2 = grouping['course'][j]
                    cost += weights[((weights.course1==c1) & (weights.course2==c2)) | ((weights.course1==c2) & (weights.course2==c1))].iloc[0,2]

        return cost

    

    def analyze_slot_assignment(self):
        slot_prefs = pd.read_csv(self.file_slot_prefs)
        grouping = pd.read_csv(self.file_grouping)

        pref_nums = {}
        for key in self.fpenalty.keys():
            pref_nums[key] = 0
        pref_nums['n'] = 0
        pref_nums['nc'] = 0

        for course in grouping['course']:
            tracker = 0
            if slot_prefs['course'].isin([course]).any():
                for key in self.fpenalty.keys():
                    if grouping.loc[(grouping['course'] == course), 'group'].iloc[0] == slot_prefs.loc[(slot_prefs['course'] == course), key].iloc[0]:
                        pref_nums[key] += 1
                        tracker += 1
                        break
                if tracker == 0: pref_nums['n'] += 1
            else:
                pref_nums['nc'] += 1

        return pref_nums



    def create_grouping_matrix(self):
        weights = pd.read_csv(self.file_weights)
        grouping = pd.read_csv(self.file_grouping)

        with open(self.file_grouping_matrix, 'w', encoding='utf-8') as outfile:  
            for grp in self.grps:
                df_group = grouping.loc[grouping['group']==grp, 'course']
                l = len(df_group)
                matrix = np.zeros((l,l))

                for i in range(l - 1):
                    for j in range(i + 1, l):
                        matrix[i][j] = weights[((weights.course1 == df_group.iloc[i]) & (weights.course2 == df_group.iloc[j])) | ((weights.course1 == df_group.iloc[i]) & (weights.course2 == df_group.iloc[j]))].iloc[0,2]
                        matrix[j][i] = matrix[i][j]

                json.dump({grp: matrix.tolist()}, outfile)
                outfile.write('\n')



    def heatmap(self):
        fig, axs = plt.subplots(ncols = 4, nrows = 3)
        
        if not os.path.exists(self.file_grouping_matrix):
            self.create_grouping_matrix()

        # In case you just want to run heatmap() without running generate_grouping(), self.slot_sizes would not have any value. 
        slot_size = []

        with open(self.file_grouping_matrix, 'r', encoding='utf-8') as infile:
            i,j = 0,0
            for line in infile:
                line_obj = json.loads(line)
                group = list(line_obj.keys())[0]
                matrix = line_obj[group]
                # Append the len of matrix as size of slot
                slot_size.append(len(matrix))
                # Create heatmap out of matrix; set the min and max value according to your data
                sns.heatmap(matrix, cmap="Reds", annot=True, cbar=False, ax=axs[j][i], vmin=0, vmax=10)
                if i==3:
                    i = 0
                    j += 1
                else:
                    i += 1

        fig.colorbar(axs[0][0].collections[0], cax=axs[2][3])

        fig.suptitle('s-p = ' + str(self.s_penalty()) + ' | prefs = ' + str(self.analyze_slot_assignment()) + ' | slot_size = ' + str(slot_size), wrap=True)

        plt.savefig(self.file_heatmap)


    
    def create_groups_list(self):
        grouping = pd.read_csv(self.file_grouping)

        groups_list = pd.DataFrame()

        for grp in self.grps:
            df_group = grouping.loc[grouping['group']==grp, 'course']
            for i in range(len(df_group)):
                groups_list = groups_list._append({'group' : grp, 'course' : df_group.iloc[i]}, ignore_index=True)
            groups_list = groups_list._append({'group': np.nan, 'course': np.nan}, ignore_index=True)

        groups_list.to_csv(self.file_groups_list, index=False)

    

    def create_common_students(self):
        weights = pd.read_csv(self.file_weights)
        spref_data = pd.read_csv(self.file_spref_data)
        grouping = pd.read_csv(self.file_grouping)

        common_students = pd.DataFrame({'group': [], 'course1': [], 'course2': [], 'roll_or_num': [], 'name': []})

        # Run over every group
        for grp in self.grps:
            # Select all the courses in group grp
            df_group = grouping.loc[grouping['group']==grp, 'course']
            l = len(df_group)

            # Run over all unique pairs of courses in a group
            for i in range(l - 1):
                for j in range(i + 1, l):
                    c1, c2 = df_group.iloc[i], df_group.iloc[j]
                    weight = weights[((weights.course1 == c1) & (weights.course2 == c2)) | ((weights.course1 == c1) & (weights.course2 == c2))].iloc[0,2]
                    # Check if the weight of the pair of courses is non-zero
                    if 0 != weight:
                        # Add the pair of courses to the csv file
                        common_students = common_students._append({'group': grp, 'course1': c1, 'course2': c2, 'roll_or_num': weight}, ignore_index=True)
                        # Select all students who are common between the two courses
                        roll_and_name_data = spref_data[(spref_data[c1]==1) & (spref_data[c2]==1)].iloc[:,:2]
                        # Add the roll and name for each common student to the csv
                        for k in range(len(roll_and_name_data)):
                            common_students = common_students._append({'roll_or_num': roll_and_name_data.iloc[k,0], 'name': roll_and_name_data.iloc[k,1]}, ignore_index=True)  

        common_students.to_csv(self.file_common_students, index=False)



    def write_info(self):
        with open(self.file_info, 'w', encoding='utf-8') as outfile:
            outfile.write('s-penalty = ' + str(self.s_penalty()))
            outfile.write('\n')
            outfile.write('faculty prefs = ' + str(self.analyze_slot_assignment()))
            outfile.write('\n')
            outfile.write('slot_size = ' + str(self.slot_sizes))
            outfile.write('\n')
            outfile.write('parameters = ' + str(self.para))



    def do_all(self):
        self.generate_grouping()
        print('s-penalty:',self.s_penalty())
        print('f-prefs: ',self.analyze_slot_assignment())
        self.heatmap()
        self.create_groups_list()
        self.create_common_students()
        self.write_info()





rd = ReadData('test_output_aug24', 'data_aug24')
# rd.do_all()

# grp = BalancedGroupCourses(rd, 'grouping_1_1-2_1-4_11', 11, [1, 1/2, 1/4])
# grp.do_all()

# ch = Changes(grp, 'change1')
# ch.do_all()