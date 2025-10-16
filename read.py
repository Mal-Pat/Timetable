import json, csv, string

output = "output2"
data = "data_jan25"

with open(f'{output}/view_grouping.jsonl', 'r') as fp:
  json_list = list(fp)

groups = {}
for json_str in json_list:
    groups |= json.loads(json_str)

with open(f'{data}/courses.csv', 'r') as fp:
  reader = csv.DictReader(fp, delimiter='\t')
  cmap = {}
  for l in reader:
    cmap[l['Code']] = l['Title']

clist = []
with open(f'{output}/share/group.csv', 'w') as gf:
  writer = csv.writer(gf, lineterminator="\n")
  for x in string.ascii_lowercase[:11]:
    for c, cname in [(c, cmap[c.split('/')[0]] if '/' in c else cmap[c]) for c in groups[x]]:
      writer.writerow([c, cname])
    writer.writerow([])

with open(f'{output}/grouping_matrix.jsonl', 'r') as fp:
  json_list = list(fp)

gmatrix = {}
for json_str in json_list:
  gmatrix |= json.loads(json_str)

s = 0
with open(f'{output}/common_students.csv', 'w') as sf:
  writer = csv.writer(sf, lineterminator='\n')
  for x in string.ascii_lowercase[:11]:
    mat = gmatrix[x]
    for i in range(len(mat)):
      codei = groups[x][i].split("/")
      for j in range(i + 1, len(mat[i])):
        if mat[i][j] > 0:
          s += mat[i][j]
          codes = [int(mat[i][j])] + codei + groups[x][j].split("/")
          writer.writerow(codes)

print(s)
