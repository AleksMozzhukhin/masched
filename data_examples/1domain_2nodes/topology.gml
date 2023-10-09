graph [
  directed 1
  multigraph 1
  node [
    id 0
    label "1"
    max_cpu 1
    max_memory 2
    domain_id 99
  ]
  node [
    id 1
    label "2"
    max_cpu 1
    max_memory 2
    domain_id 99
  ]
  edge [
    source 0
    target 1
    key 0
    bandwidth 1
    id 1
  ]
  edge [
    source 1
    target 0
    key 0
    bandwidth 1
    id 5
  ]
]
