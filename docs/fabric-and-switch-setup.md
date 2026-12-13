# Fabric design for two groups of eight

The [16-rank Kimi layout](../kimi-k3.1-1m/docs/layout.md) uses two isolated switching domains. Each switch presents eight 200 GbE interfaces through four 400 GbE cages. Each system connects one port to the switch. The other can form a point-to-point link to a peer on the other side. Check the cable, breakout lane mode, interface mapping and attainable speed for the selected hardware.

## Example breakout

For a CRS804 with the matching RouterOS interface labels, each parent uses lane groups starting at 1 and 5. The excerpt shows how the eight logical ports can join a single data bridge. Adapt the names to the device. Keep management interfaces separate. Do not apply a second bridge over an existing configuration.

```rsc
# Minimal sanitized RouterOS configuration template for CRS804-4DDQ (Switch A & Switch B)
/interface bridge
add name=fabric protocol-mode=none

/interface ethernet
set [ find default-name=qsfpdd1-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd1-5 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd2-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd2-5 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd3-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd3-5 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd4-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd4-5 ] auto-negotiation=no speed=200G-baseCR4

/interface ethernet switch
set 0 qos-hw-offloading=yes

/interface bridge port
add bridge=fabric interface=qsfpdd1-1
add bridge=fabric interface=qsfpdd1-5
add bridge=fabric interface=qsfpdd2-1
add bridge=fabric interface=qsfpdd2-5
add bridge=fabric interface=qsfpdd3-1
add bridge=fabric interface=qsfpdd3-5
add bridge=fabric interface=qsfpdd4-1
add bridge=fabric interface=qsfpdd4-5
```

## Placement inputs

Give each isolated switch rail and each direct rail a distinct address range. Use an out-of-band rendezvous reachable by all ranks. Keep addresses, device identifiers, authentication material and inventories in the deployment environment. The Kimi launcher only consumes the prepared interfaces and placement.

The GLM planner uses documentation-only networks for examples. Set `GLM_A0_CIDR`, `GLM_A1_CIDR` and, when applicable, `GLM_B0_CIDR` and `GLM_B1_CIDR` in your environment. It uses host offset 10 plus the logical node number within each range. Replace all [inventory placeholders](nodes.example.conf) with local values in an untracked file. Check the generated plan before serving.
