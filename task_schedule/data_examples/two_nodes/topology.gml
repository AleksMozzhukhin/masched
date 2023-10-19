graph [
  directed 1
  multigraph 1
  node [
    id 0
    label "1"
    max_cpu 10000
    max_memory 30000
    domain_id 1
  ]
  node [
    id 1
    label "2"
    max_cpu 10000
    max_memory 20000
    domain_id 2
  ]
  edge [
    source 0
    target 1
    key 0
    bandwidth 400
    id 1
  ]
  edge [
    source 1
    target 0
    key 0
    bandwidth 400
    id 5
  ]
]
