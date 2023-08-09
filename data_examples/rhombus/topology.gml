graph [
  directed 1
  multigraph 1
  node [
    id 0
    label "1"
    max_cpu 10000
    max_memory 30000
    domain_id 99
  ]
  node [
    id 1
    label "2"
    max_cpu 10000
    max_memory 20000
    domain_id 99
  ]
  node [
    id 2
    label "3"
    max_cpu 20000
    max_memory 10000
    domain_id 100
  ]
  node [
    id 3
    label "4"
    max_cpu 30000
    max_memory 30000
    domain_id 100
  ]
  edge [
    source 0
    target 1
    key 0
    bandwidth 40000000
    id 1
  ]
  edge [
    source 0
    target 2
    key 0
    bandwidth 40000000
    id 2
  ]
  edge [
    source 1
    target 3
    key 0
    bandwidth 40000000
    id 3
  ]
  edge [
    source 2
    target 3
    key 0
    bandwidth 40000000
    id 4
  ]
  edge [
    source 1
    target 0
    key 0
    bandwidth 40000000
    id 5
  ]
  edge [
    source 2
    target 0
    key 0
    bandwidth 40000000
    id 6
  ]
  edge [
    source 3
    target 1
    key 0
    bandwidth 40000000
    id 7
  ]
  edge [
    source 3
    target 2
    key 0
    bandwidth 40000000
    id 8
  ]
]
