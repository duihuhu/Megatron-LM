"""Prepare the booked p4d network, launch only into its active block, discover hosts."""
import argparse
import ipaddress
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CACHE = ROOT / 'local/aws-a100-parity-20261119'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')
    temporary.replace(path)


def tags(plan):
    return [{'Key': 'Name', 'Value': plan['resource_name']},
            {'Key': 'ManagedBy', 'Value': 'tfm-concord-aws-benchmark'}]


def network(ec2, plan):
    """Create no instances/EIPs; reuse only this experiment's named resources."""
    cidr = ipaddress.ip_network(plan['ssh_cidr'])
    if cidr.version != 4:
        raise ValueError('SSH ingress must be an IPv4 CIDR')
    vpc = plan['vpc_id']
    subnets = ec2.describe_subnets(Filters=[{'Name': 'vpc-id', 'Values': [vpc]}])['Subnets']
    own = [s for s in subnets if s['AvailabilityZone'] == plan['availability_zone']
           and s['CidrBlock'] == plan['subnet_cidr']
           and any(t['Key'] == 'Name' and t['Value'] == plan['resource_name'] for t in s.get('Tags', []))]
    if own:
        subnet = own[0]['SubnetId']
    else:
        proposed = ipaddress.ip_network(plan['subnet_cidr'])
        if any(proposed.overlaps(ipaddress.ip_network(s['CidrBlock'])) for s in subnets):
            raise RuntimeError('Planned subnet overlaps an existing subnet')
        subnet = ec2.create_subnet(VpcId=vpc, AvailabilityZone=plan['availability_zone'],
            CidrBlock=plan['subnet_cidr'], TagSpecifications=[{'ResourceType': 'subnet', 'Tags': tags(plan)}])['Subnet']['SubnetId']
    groups = ec2.describe_security_groups(Filters=[{'Name': 'group-name', 'Values': [plan['resource_name']]},
                                                   {'Name': 'vpc-id', 'Values': [vpc]}])['SecurityGroups']
    if groups:
        group = groups[0]['GroupId']
        if not any(t['Key'] == 'ManagedBy' and t['Value'] == 'tfm-concord-aws-benchmark' for t in groups[0].get('Tags', [])):
            raise RuntimeError('Refusing to alter an unmanaged security group')
    else:
        group = ec2.create_security_group(VpcId=vpc, GroupName=plan['resource_name'],
            Description='Concord p4d: EFA self traffic and key-authenticated SSH',
            TagSpecifications=[{'ResourceType': 'security-group', 'Tags': tags(plan)}])['GroupId']
    permissions = [dict(IpProtocol='-1', UserIdGroupPairs=[dict(GroupId=group)]),
                   dict(IpProtocol='tcp', FromPort=22, ToPort=22, IpRanges=[dict(CidrIp=plan['ssh_cidr'])])]
    for permission in permissions:
        try:
            ec2.authorize_security_group_ingress(GroupId=group, IpPermissions=[permission])
        except Exception as error:
            if getattr(error, 'response', {}).get('Error', {}).get('Code') != 'InvalidPermission.Duplicate':
                raise
    try:
        ec2.authorize_security_group_egress(GroupId=group,
            IpPermissions=[dict(IpProtocol='-1', UserIdGroupPairs=[dict(GroupId=group)])])
    except Exception as error:
        if getattr(error, 'response', {}).get('Error', {}).get('Code') != 'InvalidPermission.Duplicate':
            raise
    public = Path(plan['public_key_file']).expanduser().read_bytes().strip()
    keys = ec2.describe_key_pairs(Filters=[dict(Name='key-name', Values=[plan['key_name']])], IncludePublicKey=True)['KeyPairs']
    if keys:
        if keys[0]['PublicKey'].split()[:2] != public.decode().split()[:2]:
            raise RuntimeError('Existing AWS key name has a different public key')
    else:
        ec2.import_key_pair(KeyName=plan['key_name'], PublicKeyMaterial=public,
                            TagSpecifications=[{'ResourceType': 'key-pair', 'Tags': tags(plan)}])
    gateways = ec2.describe_internet_gateways(Filters=[dict(Name='attachment.vpc-id', Values=[vpc])])['InternetGateways']
    if not gateways:
        gateway = ec2.create_internet_gateway(TagSpecifications=[{'ResourceType': 'internet-gateway', 'Tags': tags(plan)}])['InternetGateway']['InternetGatewayId']
        ec2.attach_internet_gateway(InternetGatewayId=gateway, VpcId=vpc)
    else:
        gateway = gateways[0]['InternetGatewayId']
    tables = ec2.describe_route_tables(Filters=[dict(Name='vpc-id', Values=[vpc]),
                                              dict(Name='tag:Name', Values=[plan['resource_name']])])['RouteTables']
    table = tables[0] if tables else ec2.create_route_table(VpcId=vpc,
        TagSpecifications=[{'ResourceType': 'route-table', 'Tags': tags(plan)}])['RouteTable']
    routes = [r for r in table.get('Routes', []) if r.get('DestinationCidrBlock') == '0.0.0.0/0']
    if not routes:
        ec2.create_route(RouteTableId=table['RouteTableId'], DestinationCidrBlock='0.0.0.0/0', GatewayId=gateway)
    elif routes[0].get('GatewayId') != gateway:
        raise RuntimeError('Experiment route table has an unexpected default route')
    if not any(a.get('SubnetId') == subnet for a in table.get('Associations', [])):
        ec2.associate_route_table(RouteTableId=table['RouteTableId'], SubnetId=subnet)
    return dict(subnet_id=subnet, security_group_id=group, key_name=plan['key_name'],
                internet_gateway_id=gateway, route_table_id=table['RouteTableId'], ssh_cidr=plan['ssh_cidr'])


def request(plan, resources, root_device='/dev/sda1'):
    common = dict(SubnetId=resources['subnet_id'], Groups=[resources['security_group_id']], DeleteOnTermination=True)
    interfaces = [dict(common, NetworkCardIndex=0, DeviceIndex=0, InterfaceType='interface')]
    interfaces += [dict(common, NetworkCardIndex=card, DeviceIndex=1 if card == 0 else 0,
                        InterfaceType='efa-only') for card in range(4)]
    return dict(ImageId=plan['image_id'], InstanceType=plan['instance_type'],
                MinCount=4, MaxCount=4, KeyName=resources['key_name'], ClientToken=plan['client_token'],
                InstanceMarketOptions=dict(MarketType='capacity-block'),
                CapacityReservationSpecification=dict(CapacityReservationTarget=dict(
                    CapacityReservationId=plan['capacity_reservation_id'])),
                NetworkInterfaces=interfaces, MetadataOptions=dict(HttpTokens='required', HttpEndpoint='enabled'),
                BlockDeviceMappings=[dict(DeviceName=root_device, Ebs=dict(VolumeSize=plan['root_volume_gib'],
                    VolumeType='gp3', DeleteOnTermination=True, Encrypted=True))],
                TagSpecifications=[dict(ResourceType='instance', Tags=tags(plan))])


def instances(ec2, plan):
    return [i for page in ec2.get_paginator('describe_instances').paginate(Filters=[
        dict(Name='capacity-reservation-id', Values=[plan['capacity_reservation_id']]),
        dict(Name='instance-state-name', Values=['pending', 'running', 'stopping', 'stopped'])])
        for reservation in page['Reservations'] for i in reservation['Instances']]


def launch(ec2, plan, resources):
    reservation = ec2.describe_capacity_reservations(
        CapacityReservationIds=[plan['capacity_reservation_id']])['CapacityReservations'][0]
    if reservation['State'] != 'active':
        raise RuntimeError(f"Capacity block is {reservation['State']}; starts {reservation.get('StartDate')}; no instances launched")
    if reservation['InstanceType'] != plan['instance_type'] or reservation['AvailabilityZone'] != plan['availability_zone']:
        raise RuntimeError('Capacity reservation type/AZ does not match plan')
    current = instances(ec2, plan)
    if current:
        if len(current) != 4:
            raise RuntimeError('Partial existing cluster; inspect before launching more instances')
        return [i['InstanceId'] for i in current]
    image = ec2.describe_images(ImageIds=[plan['image_id']])['Images'][0]
    if image['State'] != 'available' or image['OwnerId'] != '898082745236':
        raise RuntimeError('Expected official AWS DLAMI is not available')
    response = ec2.run_instances(**request(plan, resources, image['RootDeviceName']))
    return [i['InstanceId'] for i in response['Instances']]


def discover(ec2, plan, allocate=False):
    current = sorted(instances(ec2, plan), key=lambda i: (i.get('LaunchTime', ''), i['InstanceId']))
    if len(current) != 4 or any(i['InstanceType'] != 'p4d.24xlarge' for i in current):
        raise RuntimeError('Need exactly four p4d instances in the booked capacity block')
    nodes = []
    for rank, instance in enumerate(current):
        efa = [n for n in instance['NetworkInterfaces'] if n.get('InterfaceType') in ('efa', 'efa-only')]
        if len(efa) != 4:
            raise RuntimeError('Expected four EFA interfaces per p4d')
        public = instance.get('PublicIpAddress')
        if not public and allocate:
            addresses = ec2.describe_addresses(Filters=[dict(Name='tag:InstanceId', Values=[instance['InstanceId']])])['Addresses']
            address = addresses[0] if addresses else ec2.allocate_address(Domain='vpc',
                TagSpecifications=[dict(ResourceType='elastic-ip', Tags=tags(plan) + [dict(Key='InstanceId', Value=instance['InstanceId'])])])
            primary = next(n for n in instance['NetworkInterfaces']
                           if n['Attachment']['NetworkCardIndex'] == 0 and n['Attachment']['DeviceIndex'] == 0)
            ec2.associate_address(AllocationId=address['AllocationId'], NetworkInterfaceId=primary['NetworkInterfaceId'])
            public = address['PublicIp']
        if not public:
            raise RuntimeError('Public IP missing; run discover --allocate-addresses after launching')
        nodes.append(dict(rank=rank, instance_id=instance['InstanceId'], public_ip=public,
                          private_ip=instance['PrivateIpAddress']))
    config = json.loads((HERE / 'cluster.template.json').read_text(encoding='utf-8'))
    config['nodes'] = nodes
    save(CACHE / 'cluster.json', config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['network', 'plan', 'launch', 'wait', 'discover'])
    parser.add_argument('--allocate-addresses', action='store_true')
    args = parser.parse_args()
    import boto3
    plan = json.loads((HERE / 'launch.json').read_text(encoding='utf-8'))
    ec2 = boto3.client('ec2', region_name=plan['region'])
    if args.action == 'network':
        value = network(ec2, plan)
        save(CACHE / 'resources.json', value)
    elif args.action == 'discover':
        value = discover(ec2, plan, args.allocate_addresses)
    elif args.action == 'wait':
        ids = json.loads((CACHE / 'instance-ids.json').read_text(encoding='utf-8'))
        if len(ids) != 4:
            raise RuntimeError('Expected the four recorded capacity-block instance IDs')
        print('Waiting for the four recorded instances to become running/status-ok...', flush=True)
        ec2.get_waiter('instance_running').wait(InstanceIds=ids)
        ec2.get_waiter('instance_status_ok').wait(InstanceIds=ids)
        value = dict(instance_ids=ids, status='running/status-ok')
    else:
        resources = json.loads((CACHE / 'resources.json').read_text(encoding='utf-8'))
        value = request(plan, resources) if args.action == 'plan' else launch(ec2, plan, resources)
        save(CACHE / ('run-instances-request.json' if args.action == 'plan' else 'instance-ids.json'), value)
    print(json.dumps(value, indent=2, default=str))


if __name__ == '__main__':
    main()
