from Schemas.graph_representation import SchemaGraph, Table


def gen_ergastf1_schema(csv_path):
    """Complete 14-table ErgastF1 schema with exact CSV row counts and queried attributes."""

    schema = SchemaGraph()

    schema.add_table(Table(
        'circuits',
        primary_key=['circuitid'],
        attributes=['circuitid', 'circuitref', 'name', 'location', 'country', 'lat', 'lng', 'alt', 'url'],
        irrelevant_attributes=['circuitref', 'url', 'location'],
        csv_file_location=csv_path.format('circuits'),
        table_size=73,
    ))

    schema.add_table(Table(
        'constructorresults',
        primary_key=['constructorresultsid'],
        attributes=['constructorresultsid', 'raceid', 'constructorid', 'points', 'status'],
        irrelevant_attributes=[],
        csv_file_location=csv_path.format('constructorresults'),
        table_size=11082,
    ))

    schema.add_table(Table(
        'constructors',
        primary_key=['constructorid'],
        attributes=['constructorid', 'constructorref', 'name', 'nationality', 'url'],
        irrelevant_attributes=['constructorref', 'url'],
        csv_file_location=csv_path.format('constructors'),
        table_size=208,
    ))

    schema.add_table(Table(
        'constructorstandings',
        primary_key=['constructorstandingsid'],
        attributes=['constructorstandingsid', 'raceid', 'constructorid', 'points', 'position', 'positiontext', 'wins'],
        irrelevant_attributes=[],
        csv_file_location=csv_path.format('constructorstandings'),
        table_size=11836,
    ))

    schema.add_table(Table(
        'drivers',
        primary_key=['driverid'],
        attributes=['driverid', 'driverref', 'number', 'code', 'forename', 'surname', 'dob', 'nationality', 'url'],
        irrelevant_attributes=['driverref', 'code', 'forename', 'surname', 'dob', 'url'],
        csv_file_location=csv_path.format('drivers'),
        table_size=840,
    ))

    schema.add_table(Table(
        'driverstandings',
        primary_key=['driverstandingsid'],
        attributes=['driverstandingsid', 'raceid', 'driverid', 'points', 'position', 'positiontext', 'wins'],
        irrelevant_attributes=[],
        csv_file_location=csv_path.format('driverstandings'),
        table_size=31578,
    ))

    schema.add_table(Table(
        'laptimes',
        attributes=['raceid', 'driverid', 'lap', 'position', 'time', 'milliseconds'],
        irrelevant_attributes=['time'],
        csv_file_location=csv_path.format('laptimes'),
        table_size=420369,
    ))

    schema.add_table(Table(
        'pitstops',
        attributes=['raceid', 'driverid', 'stop', 'lap', 'time', 'duration', 'milliseconds'],
        irrelevant_attributes=['time', 'duration'],
        csv_file_location=csv_path.format('pitstops'),
        table_size=6070,
    ))

    schema.add_table(Table(
        'qualifying',
        primary_key=['qualifyid'],
        attributes=['qualifyid', 'raceid', 'driverid', 'constructorid', 'number', 'position', 'q1', 'q2', 'q3'],
        irrelevant_attributes=['q1', 'q2', 'q3'],
        csv_file_location=csv_path.format('qualifying'),
        table_size=7397,
    ))

    schema.add_table(Table(
        'races',
        primary_key=['raceid'],
        attributes=['raceid', 'year', 'round', 'circuitid', 'name', 'date', 'time', 'url'],
        irrelevant_attributes=['date', 'time', 'url'],
        csv_file_location=csv_path.format('races'),
        table_size=976,
    ))

    schema.add_table(Table(
        'results',
        primary_key=['resultid'],
        attributes=['resultid', 'raceid', 'driverid', 'constructorid', 'number', 'grid', 'position', 'positiontext',
                    'positionorder', 'points', 'laps', 'time', 'milliseconds', 'fastestlap', 'rank',
                    'fastestlaptime', 'fastestlapspeed', 'statusid'],
        irrelevant_attributes=['time', 'fastestlaptime', 'fastestlapspeed'],
        csv_file_location=csv_path.format('results'),
        table_size=23657,
    ))

    schema.add_table(Table(
        'seasons',
        primary_key=['year'],
        attributes=['year', 'url'],
        irrelevant_attributes=['url'],
        csv_file_location=csv_path.format('seasons'),
        table_size=68,
    ))

    schema.add_table(Table(
        'status',
        primary_key=['statusid'],
        attributes=['statusid', 'status'],
        irrelevant_attributes=[],
        csv_file_location=csv_path.format('status'),
        table_size=134,
    ))

    schema.add_table(Table(
        'target',
        primary_key=['targetid'],
        attributes=['targetid', 'raceid', 'driverid', 'win'],
        irrelevant_attributes=[],
        csv_file_location=csv_path.format('target'),
        table_size=31578,
    ))

    schema.add_relationship('races', 'circuitid', 'circuits', 'circuitid')
    schema.add_relationship('races', 'year', 'seasons', 'year')
    schema.add_relationship('constructorresults', 'raceid', 'races', 'raceid')
    schema.add_relationship('constructorresults', 'constructorid', 'constructors', 'constructorid')
    schema.add_relationship('constructorstandings', 'raceid', 'races', 'raceid')
    schema.add_relationship('constructorstandings', 'constructorid', 'constructors', 'constructorid')
    schema.add_relationship('driverstandings', 'raceid', 'races', 'raceid')
    schema.add_relationship('driverstandings', 'driverid', 'drivers', 'driverid')
    schema.add_relationship('laptimes', 'raceid', 'races', 'raceid')
    schema.add_relationship('laptimes', 'driverid', 'drivers', 'driverid')
    schema.add_relationship('pitstops', 'raceid', 'races', 'raceid')
    schema.add_relationship('pitstops', 'driverid', 'drivers', 'driverid')
    schema.add_relationship('qualifying', 'raceid', 'races', 'raceid')
    schema.add_relationship('qualifying', 'driverid', 'drivers', 'driverid')
    schema.add_relationship('qualifying', 'constructorid', 'constructors', 'constructorid')
    schema.add_relationship('results', 'raceid', 'races', 'raceid')
    schema.add_relationship('results', 'driverid', 'drivers', 'driverid')
    schema.add_relationship('results', 'constructorid', 'constructors', 'constructorid')
    schema.add_relationship('results', 'statusid', 'status', 'statusid')
    schema.add_relationship('target', 'raceid', 'races', 'raceid')
    schema.add_relationship('target', 'driverid', 'drivers', 'driverid')

    return schema
