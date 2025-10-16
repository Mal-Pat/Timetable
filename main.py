import pandas as pd
import numpy as np
import os
import networkx as nx
import json
import seaborn as sns
import matplotlib.pyplot as plt

class Timetable:
    data_dir = 'data_jan25'
    spref_dir = f'{data_dir}/stud_pref'
    slot_pref_file = f'{data_dir}/slot_pref.csv'

    to_drop_dir = f'{data_dir}/to_drop'
    aliases_file = f'{data_dir}/aliases.csv'

    default_slot = 'z'
    group_names = list('abcdefghijklmnopqrstuvwxy')
    slot_names = list('ABCDEFGHIJKLMNOPQRSTUVWXY')

    def __init__(self, name, n_slots):      # creating a folder to store data for this object
        self.dir = f'{name}'
        if not os.path.exists(self.dir):
            os.makedirs(self.dir)
            os.makedirs(self.dir + "/share")
        self.grouping_file = self.dir + '/grouping.csv'
        self.weights_file = self.dir + '/weights.csv'
        self.view_grouping_file = self.dir + '/view_grouping.jsonl'
        self.grouping_matrix_file = self.dir + '/grouping_matrix.jsonl'
        self.heatmap_file = self.dir + '/share/heatmap.png'
        self.changes_to_groups_file = self.dir + '/changes_to_groups.csv'
        self.changed_view_grouping_file = self.dir + '/changed_view_grouping.jsonl'
        self.changed_grouping_matrix_file = self.dir + '/changed_grouping_matrix.jsonl'
        self.changed_heatmap_file = self.dir + '/changed_heatmap.png'
        self.n_slots = n_slots
        self.slot_usage = [0]*n_slots
        self.slots = Timetable.group_names[:n_slots]
        self.fslots = Timetable.slot_names[:n_slots]

    def read_spref_csv(self):
        run = 0
        for file in sorted(os.listdir(Timetable.spref_dir)):
            if file.endswith(".csv"):
                fname = os.path.join(Timetable.spref_dir, file)
                if run == 0:
                    self.spref_data = pd.read_csv(fname, delimiter='\t')
                    run += 1
                else:   # Merging all the students' data into one dataframe - self.spref_data
                    self.spref_data = self.spref_data.merge(pd.read_csv(fname, delimiter='\t'), how='outer')

        self.spref_data.drop(0, axis=0, inplace=True)     # Dropping the row of course credits

        self.spref_data.drop('CD', axis=1, inplace=True)  # Dropping the column of total credits CD

        for column in self.spref_data.columns[2:]:        # Substituting the 'Y' with 1 and putting 0 everywhere else
            self.spref_data[column] = self.spref_data[column].map({'Y' : 1, ' ' : 0, np.nan : 0})

    def clean_spref_data(self):                         # dropping the courses not needed in timetable
        for file in os.listdir(Timetable.to_drop_dir):
            if file.endswith(".csv"):
                fname = os.path.join(Timetable.to_drop_dir, file)
                for course in pd.read_csv(fname):
                    self.spref_data.drop(course, axis=1, inplace=True)

        aliases = pd.read_csv(Timetable.aliases_file)   # merging the same courses with different codes under one course
        for i in range(len(aliases)):
            if aliases.iloc[i,0] in self.spref_data and aliases.iloc[i,1] in self.spref_data:
              self.spref_data[aliases.iloc[i,0] + '/' + aliases.iloc[i,1]] = self.spref_data[aliases.iloc[i,0]] + self.spref_data[aliases.iloc[i,1]]
              self.spref_data.drop(aliases.iloc[i,0], axis=1, inplace=True)
              self.spref_data.drop(aliases.iloc[i,1], axis=1, inplace=True)
            elif aliases.iloc[i,0] in self.spref_data:
              self.spref_data[aliases.iloc[i,0] + '/' + aliases.iloc[i,1]] = self.spref_data[aliases.iloc[i,0]]
              self.spref_data.drop(aliases.iloc[i,0], axis=1, inplace=True)
            elif aliases.iloc[i,1] in self.spref_data:
              self.spref_data[aliases.iloc[i,0] + '/' + aliases.iloc[i,1]] = self.spref_data[aliases.iloc[i,1]]
              self.spref_data.drop(aliases.iloc[i,1], axis=1, inplace=True)
            else:
              pass

        self.sprefs = self.spref_data.iloc[:,2:]        # Extracting the sprefs and ignoring the names and roll numbers

    def generate_weights(self):
        courses = list(self.sprefs.columns)
        weights = pd.DataFrame()

        for i in range(len(courses) - 1):
            course=courses.pop(0)
            for j in range(len(courses)):
                weights = weights._append({'course1' : course, 'course2' : courses[j], 'weight' : self.sprefs.loc[self.sprefs[course]==1,courses[j]].sum()}, ignore_index=True)

        weights.to_csv(self.weights_file, index=False)    # Publishing the weights in csv file

    def create_graph(self):
        w_data = pd.read_csv(self.weights_file)           # reading weights data from the csv file

        graph = nx.Graph()             # creating graph
        for i in range(len(w_data)):
            graph.add_edge(w_data.iloc[i,0], w_data.iloc[i,1], weight = w_data.iloc[i,2])

        for node in graph.nodes():     # assigning default group to each
            graph.nodes[node]['group'] = Timetable.default_slot

        self.num_nodes = len(graph.nodes())

        return graph

    # Meant to be called by another function, assign_slot
    def eliminate_edges_with_different_group_nodes(graph, edge): # Removes all edges whose endpoint nodes have differet slots
        score = 0
        for node in graph.nodes():
            if graph.nodes[node]['group'] != Timetable.default_slot:
                # removing edges of different group nodes attached to first [0] node of edge
                if graph.nodes[node]['group'] != graph.nodes[edge[0]]['group'] and graph.has_edge(edge[0], node):
                    score += graph[edge[0]][node]['weight']
                    graph.remove_edge(edge[0], node)
                # removing edges of different group nodes attached to second [1] node of edge
                if graph.nodes[node]['group'] != graph.nodes[edge[1]]['group'] and graph.has_edge(edge[1], node):
                    score += graph[edge[1]][node]['weight']
                    graph.remove_edge(edge[1], node)
        return graph, score

    # Give copy of graph to this function
    def assign_groups_to_max_edge_nodes(self, graph): # Assigns slots to the nodes of edge with max weight such that score is maximized
        # Finding edge with maximum weight
        max_edge = max(graph.edges(data=True), key = lambda x : x[2].get('weight', 0) if ((graph.nodes[x[0]]['group']!=graph.nodes[x[1]]['group']) or (graph.nodes[x[0]]['group']==Timetable.default_slot or graph.nodes[x[1]]['group']==Timetable.default_slot)) else -1)

        info_dict = {'score' : -1, 'graph' : graph, 'slot0' : -1, 'slot1' : -1, 'slot_sum' : -1}

        # Case where both nodes of max_edge have no group assigned to them.
        if graph.nodes[max_edge[0]]['group'] == Timetable.default_slot and graph.nodes[max_edge[1]]['group'] == Timetable.default_slot:
            # Taking all possible (slot0,slot1) pairs
            for s0 in range(self.n_slots):
                for s1 in range(self.n_slots):
                    # Creating test_graph and assigning slots to the max_edge nodes
                    test_graph = graph.copy()
                    test_graph.nodes[max_edge[0]]['group'] = self.slots[s0]
                    test_graph.nodes[max_edge[1]]['group'] = self.slots[s1]

                    test_graph, score = Timetable.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                    slot_sum = self.slot_usage[s0] + self.slot_usage[s1]

                    if score > info_dict['score'] or (score == info_dict['score'] and slot_sum < info_dict['slot_sum']):
                        info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot0' : s0, 'slot1' : s1, 'slot_sum' : slot_sum})

                    # After this point, other group pairs will not contribute to any increase in score, so we can break
                    if self.slot_usage[s0]==0 and self.slot_usage[s1]==0:
                        break

        # Case where only the first [0] node of max_edge has no group assigned to it.
        elif graph.nodes[max_edge[0]]['group']==Timetable.default_slot and graph.nodes[max_edge[1]]['group']!=Timetable.default_slot:
            for s0 in range(self.n_slots):
                # Creating test_graph and assigning slots to the first [0] max_edge node
                test_graph = graph.copy()
                test_graph.nodes[max_edge[0]]['group'] = self.slots[s0]

                test_graph, score = Timetable.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                slot_sum = self.slot_usage[s0]

                if score > info_dict['score'] or (score == info_dict['score'] and slot_sum < info_dict['slot_sum']):
                    info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot0' : s0, 'slot_sum' : slot_sum})

                # After this point, other group pairs will not contribute to any increase in score, so we can break
                if self.slot_usage[s0]==0:
                    break

        # Case where only the second node of max_edge has no group assigned to it.
        elif graph.nodes[max_edge[1]]['group']==Timetable.default_slot and graph.nodes[max_edge[0]]['group']!=Timetable.default_slot:
            for s1 in range(self.n_slots):
                # Creating test_graph and assigning slots to the second [1] max_edge node
                test_graph = graph.copy()
                test_graph.nodes[max_edge[1]]['group'] = self.slots[s1]

                test_graph, score = Timetable.eliminate_edges_with_different_group_nodes(test_graph, max_edge)
                slot_sum = self.slot_usage[s1]

                if score > info_dict['score'] or (score == info_dict['score'] and slot_sum < info_dict['slot_sum']):
                    info_dict.update({'score' : score, 'graph' : test_graph.copy(), 'slot1' : s1, 'slot_sum' : slot_sum})

                # After this point, other group pairs will not contribute to any increase in score, so we can break
                if self.slot_usage[s1]==0:
                    break

        else:   # Case where both nodes of max_edge have slots assigned to them.
            pass

        return info_dict

    def generate_grouping(self, graph):
        while(True):
            print(self.slot_usage)
            info_dict = self.assign_groups_to_max_edge_nodes(graph)
            graph = info_dict['graph']
            s0, s1 = info_dict['slot0'], info_dict['slot1']
            if s0 >= 0:
                self.slot_usage[s0] = self.slot_usage[s0] + 1
            if s1 >= 0:
                self.slot_usage[s1] = self.slot_usage[s1] + 1
            if sum(self.slot_usage) == self.num_nodes:
                break

        # Converting self.grouped_graph into a dataframe
        grouping = pd.DataFrame([('group','course')]+[(node_data[1]['group'], node_data[0]) for node_data in graph.nodes(data=True)])

        # Publishing the grouping to a csv file
        grouping.to_csv(self.grouping_file, index=False, header=False)

        # Creating an empty csv file for adding changes to the grouping
        if not os.path.exists(self.changes_to_groups_file):
            pd.DataFrame({'course':[],'group':[]}).to_csv(self.changes_to_groups_file, index=False)

    def view_grouping(self):
        # Reading grouping data
        g_data = pd.read_csv(self.grouping_file)

        with open(self.view_grouping_file, 'w', encoding='utf-8') as file:
            for group in self.slots:
                df_group = g_data.loc[g_data['group']==group, 'course']
                group_courses = []
                for i in range(len(df_group)):
                    group_courses.append(df_group.iloc[i])
                json.dump({group: group_courses}, file)
                file.write('\n')

    def changed_view_grouping(self, g_data):

        with open(self.changed_view_grouping_file, 'w', encoding='utf-8') as file:
            for group in self.slots:
                df_group = g_data.loc[g_data['group']==group, 'course']
                group_courses = []
                for i in range(len(df_group)):
                    group_courses.append(df_group.iloc[i])
                json.dump({group: group_courses}, file)
                file.write('\n')

    def s_penalty(self):
        W = pd.read_csv(self.weights_file)         # Reading weights and grouping data
        G = pd.read_csv(self.grouping_file)

        cost = 0

        for i in range(len(G)-1):
            for j in range(i+1, len(G)):
                if G['group'][i] == G['group'][j]:
                    c1 = G['course'][i]
                    c2 = G['course'][j]
                    cost += W[((W.course1==c1) & (W.course2==c2)) | ((W.course1==c2) & (W.course2==c1))].iloc[0,2]

        return cost

    def changed_s_penalty(self, g_data):
        W = pd.read_csv(self.weights_file)         # Reading weights and grouping data
        G = g_data.to_numpy()

        cost = 0

        for i in range(len(G)-1):
            for j in range(i+1, len(G)):
                if G[i][0] == G[j][0]:
                    cost += W[((W.course1==G[i][1]) & (W.course2==G[j][1])) | ((W.course1==G[j][1]) & (W.course2==G[i][1]))].iloc[0,2]

        return cost

    def create_grouping_matrix(self):
        w_data = pd.read_csv(self.weights_file)    # Reading weights and grouping data
        with open(self.view_grouping_file, 'r', encoding='utf-8') as infile, open(self.grouping_matrix_file, 'w', encoding='utf-8') as outfile:
            for line in infile:
                obj = json.loads(line)
                group = list(obj.keys())[0]
                g_courses = obj[group]
                l = len(g_courses)
                matrix = np.zeros((l,l))
                for i in range(l - 1):
                    for j in range(i + 1, l):
                        matrix[i][j] = w_data[((w_data.course1 == g_courses[i]) & (w_data.course2 == g_courses[j])) | ((w_data.course1 == g_courses[i]) & (w_data.course2 == g_courses[j]))].iloc[0,2]
                        matrix[j][i] = matrix[i][j]
                json.dump({group: matrix.tolist()}, outfile)
                outfile.write('\n')

    def changed_create_grouping_matrix(self):
        w_data = pd.read_csv(self.weights_file)    # Reading weights and grouping data
        with open(self.changed_view_grouping_file, 'r', encoding='utf-8') as infile, open(self.changed_grouping_matrix_file, 'w', encoding='utf-8') as outfile:
            for line in infile:
                obj = json.loads(line)
                group = list(obj.keys())[0]
                g_courses = obj[group]
                l = len(g_courses)
                matrix = np.zeros((l,l))
                for i in range(l - 1):
                    for j in range(i + 1, l):
                        matrix[i][j] = w_data[((w_data.course1 == g_courses[i]) & (w_data.course2 == g_courses[j])) | ((w_data.course1 == g_courses[i]) & (w_data.course2 == g_courses[j]))].iloc[0,2]
                        matrix[j][i] = matrix[i][j]
                json.dump({group: matrix.tolist()}, outfile)
                outfile.write('\n')

    def heatmap(self):
        fig, axs = plt.subplots(ncols = 4, nrows = 3)
        with open(self.grouping_matrix_file, 'r', encoding='utf-8') as infile:
            i,j = 0,0
            for line in infile:
                obj = json.loads(line)
                group = list(obj.keys())[0]
                matrix = obj[group]
                sns.heatmap(matrix, cmap="Reds", annot=True, cbar=False, ax=axs[j][i], vmin=0, vmax=5)
                if i==3:
                    i = 0
                    j += 1
                else:
                    i += 1

        fig.colorbar(axs[0][0].collections[0], cax=axs[2][3])
        plt.savefig(self.heatmap_file)
        plt.show()

    def changed_heatmap(self):
        fig, axs = plt.subplots(ncols = 4, nrows = 3)
        with open(self.changed_grouping_matrix_file, 'r', encoding='utf-8') as infile:
            i,j = 0,0
            for line in infile:
                obj = json.loads(line)
                group = list(obj.keys())[0]
                matrix = obj[group]
                sns.heatmap(matrix, cmap="Reds", annot=True, cbar=False, ax=axs[j][i], vmin=0, vmax=5)
                if i==3:
                    i = 0
                    j += 1
                else:
                    i += 1

        fig.colorbar(axs[0][0].collections[0], cax=axs[2][3])
        plt.savefig(self.changed_heatmap_file)
        plt.show()

    def changes_to_groups(self):
        changes = pd.read_csv(self.changes_to_groups_file)
        groups = pd.read_csv(self.grouping_file)
        for i in range(len(changes)):
            groups.loc[groups['course']==changes['course'][i], 'group'] = changes['group'][i]
        print('changed s-penalty:',self.changed_s_penalty(groups))
        self.changed_view_grouping(groups)
        self.changed_create_grouping_matrix()
        self.changed_heatmap()

    def read_data(self):
        self.read_spref_csv()
        self.clean_spref_data()
        self.generate_weights()

    def find_grouping(self):
        self.generate_grouping(self.create_graph())
        self.view_grouping()
        print('s-penalty:', self.s_penalty())
        self.create_grouping_matrix()

if __name__ == "__main__":
    # Create an object by giving the name of the output folder where results will be stored and number of slots as input

    output = Timetable('output2', 11)
    output.read_data()             # Reads data and generates weights
    output.find_grouping()         # Generates grouping for all groups
    output.heatmap()               # Generates the heatmap for all the groups
    #output.changes_to_groups()     # Calculates changed s-penalty after reading the changes_to_groups.csv file