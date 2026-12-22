import csv, sys
with open(sys.argv[1]) as f, open(sys.argv[2], 'w') as o:
    for r in csv.DictReader(f):
        o.write('%s %s %s %s %s %s %s %s\n' % (r['t'], r['x'], r['y'], r['z'], r['qx'], r['qy'], r['qz'], r['qw']))
