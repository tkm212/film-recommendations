import { test } from 'node:test';
import assert from 'node:assert/strict';
import { filterAndSort, readFilters } from '../src/lib/library.mjs';
const films = [
 {title:'Paris, Texas',director:'Wim Wenders',genres:['Drama'],language:'English',year:'1984',rating:'5',date:'2026-01-01'},
 {title:'Perfect Days',director:'Wim Wenders',genres:['Drama'],language:'Japanese',year:'2023',rating:'4.5',date:'2026-02-01'},
 {title:'Solaris',director:'Andrei Tarkovsky',genres:['Science Fiction'],language:'Russian',year:'1972',rating:'',date:''},
];
test('search by director; sort rating',()=>assert.deepEqual(filterAndSort(films,{search:'wenders',sort:'rating'}).map(f=>f.title),['Paris, Texas','Perfect Days']));
test('unrated rather than zero',()=>assert.deepEqual(filterAndSort(films,{rating:'unrated'}).map(f=>f.title),['Solaris']));
test('combined filters',()=>assert.deepEqual(filterAndSort(films,{genre:'Drama',language:'Japanese',decade:'2020',rating:'4'}).map(f=>f.title),['Perfect Days']));
test('shareable filters',()=>assert.equal(readFilters('?genre=Science+Fiction&sort=title').genre,'Science Fiction'));
